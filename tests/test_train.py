"""Check how the DAS direction is updated in training."""
import pytest
import pyvene as pv
import torch

from data import Dataset
from interventions import intervention_config
from train import train_das


@pytest.fixture
def get_updates(tokenizer, model, monkeypatch):
    """Get the gradient and learning rate of each update in training (without updating the weights)."""
    dataset = Dataset.load_from("syntaxgym/agr_sv_num_pp")

    def run(num_batches, grad_steps):
        updates = []

        def step(self, closure=None):
            group, = self.param_groups
            updates.append((group["params"][0].grad.clone(), group["lr"]))

        monkeypatch.setattr(torch.optim.Adam, "step", step)
        torch.manual_seed(0)
        intervenable = pv.IntervenableModel(
            intervention_config("block_output", pv.LowRankRotatedSpaceIntervention, 0, 1), model)
        intervenable.disable_model_gradients()
        batches = dataset.sample_batches(tokenizer, 4, num_batches)
        train_das(intervenable, batches, batches[:1], 0, dataset.first_var_pos, "last", 100, grad_steps, lr=5e-3)
        grads, lrs = zip(*updates)
        return torch.stack(grads), lrs

    return run


@pytest.mark.parametrize("num_batches, grad_steps", [(8, 2), (8, 4), (7, 2), (7, 3)])
def test_each_batch_is_used_in_one_update(get_updates, num_batches, grad_steps):
    batch_grads, _ = get_updates(num_batches, 1)
    assert len(batch_grads) == num_batches and batch_grads.abs().amax(dim=(1, 2)).min() > 0

    # an update is on the next grad_steps batches, or on the rest of them if there are fewer left
    grads, lrs = get_updates(num_batches, grad_steps)
    expected = torch.stack([x.sum(dim=0) for x in batch_grads.split(grad_steps)])
    assert grads.shape == expected.shape
    torch.testing.assert_close(grads, expected, rtol=1e-4, atol=1e-7)

    # the learning rate schedule only depends on the number of updates
    assert lrs == get_updates(len(expected), 1)[1]
