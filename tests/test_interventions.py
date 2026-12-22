"""Check interventions against activations patched by hand."""
import pytest
import pyvene as pv
import torch

from data import Dataset
from eval import eval
from interventions import PooledLowRankRotatedSpaceIntervention, intervention_config
from train import train_das
from utils import get_last_token

LAYER = 0


def make_intervenable(model, intervention_type, num_dims=1):
    intervenable = pv.IntervenableModel(
        intervention_config("block_output", intervention_type, LAYER, num_dims), model)
    intervenable.disable_model_gradients()
    return intervenable


@torch.no_grad()
def run_block(model, inputs, edit=None):
    """Get the output of LAYER, optionally edited in place, and the log probs of the next token."""
    stored = {}

    def hook(module, args, output):
        hidden = output[0].clone()
        if edit is not None:
            edit(hidden)
        stored["hidden"] = hidden
        return (hidden,) + output[1:]

    handle = model.gpt_neox.layers[LAYER].register_forward_hook(hook)
    logits = model(**inputs).logits
    handle.remove()
    return stored["hidden"], get_last_token(logits, inputs["attention_mask"]).log_softmax(dim=-1)


@pytest.mark.parametrize("task", ["agr_sv_num_subj-relc", "cleft", "garden_mvrr", "gss_subord"])
def test_each_sentence_uses_its_own_positions(task, model, tokenizer):
    """The source is read at its own token position, and the base is collected and patched at its own."""
    dataset = Dataset.load_from(f"syntaxgym/{task}")
    batches = dataset.sample_batches(tokenizer, 4, 4, seed=42)
    vanilla = make_intervenable(model, pv.VanillaIntervention, 0)
    das = make_intervenable(model, pv.LowRankRotatedSpaceIntervention)
    rows, num_misaligned = torch.arange(4), 0

    for pos_i in range(dataset.first_var_pos, dataset.length):
        for batch in batches:
            src_pos, base_pos = [torch.tensor([x[pos_i][0] for x in y]) for y in batch.compute_pos("last")]
            if -1 in src_pos:
                continue
            num_misaligned += (src_pos != base_pos).sum()

            # patch by hand
            src_hidden, _ = run_block(model, batch.src)
            base_hidden, _ = run_block(model, batch.base)

            def patch(hidden):
                hidden[rows, base_pos] = src_hidden[rows, src_pos]

            _, expected = run_block(model, batch.base, patch)

            data, _, activations = eval(vanilla, [batch], LAYER, pos_i, "last")
            torch.testing.assert_close(torch.tensor([d["p_src"] for d in data]), expected[rows, batch.src_labels])
            torch.testing.assert_close(torch.tensor([d["p_base"] for d in data]), expected[rows, batch.base_labels])
            torch.testing.assert_close(torch.stack([x for x, _ in activations]), base_hidden[rows, base_pos])

            _, _, activations, _, _ = train_das(das, [batch], [batch], LAYER, pos_i, "last", 1, 1, 5e-3)
            torch.testing.assert_close(torch.stack([x for x, _ in activations]), base_hidden[rows, base_pos])
            assert [label for _, label in activations] == batch.base_types

    assert num_misaligned > 0, "this task can't tell whether positions are swapped"


@pytest.mark.parametrize("task", ["agr_sv_num_subj-relc", "cleft", "garden_mvrr", "gss_subord"])
def test_pooling_ignores_padding(task, model, tokenizer):
    """With all tokens of a region, the result for a pair doesn't depend on the lengths of other regions."""
    dataset = Dataset.load_from(f"syntaxgym/{task}")
    batches = dataset.sample_batches(tokenizer, 4, 4, seed=42)
    das = make_intervenable(model, PooledLowRankRotatedSpaceIntervention)
    direction = [v[0] for v in das.interventions.values()][1].rotate_layer.weight.detach()
    num_padded = 0

    for pos_i in range(dataset.first_var_pos, dataset.length):
        for batch in batches:
            # only the tokens in each region, without any padding
            src_pos, base_pos = [[x[pos_i] for x in y] for y in (batch.alignment_src, batch.alignment_base)]
            if [] in src_pos + base_pos:
                continue
            num_padded += len({len(x) for x in src_pos + base_pos}) > 1
            data, _, activations = eval(das, [batch], LAYER, pos_i, "all")
            _, _, train_activations, _, _ = train_das(das, [batch], [batch], LAYER, pos_i, "all", 1, 1, 5e-3)

            # patch each pair by hand
            base_hidden = []
            for i in range(4):
                src, base = [{k: v[[i]] for k, v in x.items()} for x in (batch.src, batch.base)]
                pooled = (run_block(model, src)[0][0, src_pos[i]] @ direction).mean(dim=0)
                base_hidden.extend(run_block(model, base)[0][0, base_pos[i]])

                def patch(hidden):
                    hidden[0, base_pos[i]] += (pooled - hidden[0, base_pos[i]] @ direction) @ direction.T

                _, expected = run_block(model, base, patch)
                assert data[i]["p_src"] == pytest.approx(expected[0, batch.src_labels[i]].item(), abs=1e-5)
                assert data[i]["p_base"] == pytest.approx(expected[0, batch.base_labels[i]].item(), abs=1e-5)

            torch.testing.assert_close(torch.stack([x for x, _ in activations]), torch.stack(base_hidden))
            torch.testing.assert_close(torch.stack([x for x, _ in train_activations]), torch.stack(base_hidden))
            labels = [label for x, label in zip(base_pos, batch.base_types) for _ in x]
            assert [label for _, label in activations] == labels

    assert num_padded > 0, "this task has no regions with different numbers of tokens"
