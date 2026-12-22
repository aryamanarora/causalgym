import math
import torch
from transformers import get_linear_schedule_with_warmup

from eval import augment_data, calculate_loss, eval
from utils import get_last_token
from interventions import intervention_config, run_intervention, PooledLowRankRotatedSpaceIntervention
import pyvene as pv
from data import Batch

def train_das(
        intervenable: pv.IntervenableModel, trainset: list[Batch], evalset: list[Batch],
        layer_i: int, pos_i: int, strategy: str, eval_steps: int, grad_steps: int, lr: float,
        epochs: int=1, das_label: str="das"):
    """Train DAS or Boundless DAS on a model."""

    # setup
    data, activations, eval_activations, stats = [], [], [], {}
    total_steps = len(trainset) * epochs
    total_updates = math.ceil(total_steps / grad_steps)
    warm_up_updates = 0.1 * total_updates

    # optimizer
    optimizer_params = []
    for k, v in intervenable.interventions.items():
        if isinstance(v[0], pv.LowRankRotatedSpaceIntervention) or isinstance(v[0], PooledLowRankRotatedSpaceIntervention):
            optimizer_params.append({"params": v[0].rotate_layer.parameters()})
        elif isinstance(v[0], pv.BoundlessRotatedSpaceIntervention):
            optimizer_params.append({"params": v[0].rotate_layer.parameters()})
            optimizer_params.append({"params": v[0].intervention_boundaries, "lr": 1e-2})
    optimizer = torch.optim.Adam(optimizer_params, lr=lr)
    # print("model trainable parameters: ", count_parameters(intervenable.model))
    # print("intervention trainable parameters: ", intervenable.count_parameters())

    # scheduler
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warm_up_updates,
        num_training_steps=total_updates,
    )

    # temperature for boundless
    total_step = 0
    temperature_start = 50.0
    temperature_end = 0.1
    temperature_schedule = (
        torch.linspace(temperature_start, temperature_end, total_steps)
        .to(torch.bfloat16)
        .to(intervenable.get_device())
    )
    intervenable.set_temperature(temperature_schedule[total_step])

    # train
    iterator = trainset * epochs
    total_loss = torch.tensor(0.0).to(intervenable.get_device())

    for step, batch in enumerate(iterator):

        # inference
        _, counterfactual_outputs, base_activations = run_intervention(intervenable, batch, pos_i, strategy)

        # store activations/labels for training non-causal methods
        activations.extend(base_activations)

        # get last token logits
        logits = get_last_token(counterfactual_outputs.logits, batch.base['attention_mask'])

        # loss and backprop
        loss = calculate_loss(logits, batch.src_labels)
        total_loss += loss

        # gradient accumulation (the last update may be on fewer batches)
        if (total_step + 1) % grad_steps == 0 or total_step == total_steps - 1:

            # print stats
            stats["lr"] = scheduler.optimizer.param_groups[0]['lr']
            stats["loss"] = total_loss.item()
            for k, v in intervenable.interventions.items():
                if isinstance(v[0], pv.BoundlessRotatedSpaceIntervention):
                    stats["bound"] = v[0].intervention_boundaries.sum() * v[0].embed_dim

            # backward
            total_loss.backward()
            total_loss = torch.tensor(0.0).to(intervenable.get_device())
            optimizer.step()
            scheduler.step()
            intervenable.set_zero_grad()
            intervenable.set_temperature(temperature_schedule[total_step])

        # eval
        if (step % eval_steps == 0 or step == total_steps - 1) and step != 0:
            more_data, summary, eval_activation = eval(intervenable, evalset, layer_i, pos_i, strategy)
            if eval_activations == []:
                eval_activations = eval_activation
            stats.update(summary)
            print(step, stats)
            data.extend(augment_data(more_data, {"method": das_label, "step": step}))

        total_step += 1
    
    # return data
    diff_vector = None
    for k, v in intervenable.interventions.items():
        if isinstance(v[0], pv.LowRankRotatedSpaceIntervention) or isinstance(v[0], PooledLowRankRotatedSpaceIntervention):
            diff_vector = v[0].rotate_layer.weight.detach().detach().cpu().tolist()
            break
    intervenable._cleanup_states()
    return intervenable, data, activations, eval_activations, diff_vector


def train_feature_direction(
        method: str, intervenable: pv.IntervenableModel, activations: list[tuple[torch.tensor, str]],
        eval_activations: list[tuple[torch.tensor, str]], evalset: list[Batch], layer_i: int,
        pos_i: int, strategy: str, intervention_site: str, method_mapping: dict[str, callable]) -> tuple[list[dict], dict]:
    """Train/compute and evaluate an intervention direction on some activations."""

    # get diff vector based on method
    labels = [label for _, label in activations]
    activations = [activation.type(torch.float32) for activation, _ in activations]
    eval_labels = [label for _, label in eval_activations]
    eval_activations = [activation.type(torch.float32) for activation, _ in eval_activations]
    
    diff_vector, accuracy = method_mapping[method](activations, labels, eval_activations, eval_labels)
    diff_vector = diff_vector.to(intervenable.get_device()).unsqueeze(1)

    # new config
    eval_config = intervention_config(
        intervention_site,
        pv.LowRankRotatedSpaceIntervention if strategy != "all" else PooledLowRankRotatedSpaceIntervention,
        layer_i, 1
    )
    intervenable2 = pv.IntervenableModel(eval_config, intervenable.model)
    intervenable2.set_device(intervenable.get_device())
    intervenable2.disable_model_gradients()
    for k, v in intervenable2.interventions.items():
        if isinstance(v[0], pv.LowRankRotatedSpaceIntervention) or isinstance(v[0], PooledLowRankRotatedSpaceIntervention):
            v[0].rotate_layer.weight = diff_vector

    # eval
    data, summary, _ = eval(intervenable2, evalset, layer_i, pos_i, strategy)
    if accuracy is not None:
        summary["accuracy"] = accuracy

    # done
    intervenable2._cleanup_states()
    return augment_data(data, {"method": method, "step": -1, "accuracy": accuracy}), summary, diff_vector.detach().cpu().tolist()