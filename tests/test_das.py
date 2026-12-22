"""Check which sentences and regions are used in an experiment."""
import json
import os
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def run_experiment(tokenizer, model, monkeypatch):
    """Run an experiment without doing the training, and return what would have been trained."""
    import das
    os.makedirs("logs/das", exist_ok=True) # only created on the first import
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def run(dataset, **kwargs):
        calls = []

        def train_das(intervenable, trainset, evalset, layer_i, pos_i, *args, **kwargs):
            calls.append(SimpleNamespace(trainset=trainset, evalset=evalset, layer_i=layer_i, pos_i=pos_i))
            return intervenable, [], [], [], None

        monkeypatch.setattr(das, "train_das", train_das)
        das.experiment(**(dict(
            model="tiny", dataset=dataset, steps=100, eval_steps=25, grad_steps=1, batch_size=4,
            intervention_site="block_output", strategy="last", lr=5e-3, only_das=True,
            tokenizer=tokenizer, gpt=model) | kwargs))
        return calls

    return run


@pytest.mark.parametrize("hparam_non_das", [True, False], ids=["dev", "test"])
def test_eval_sentences_are_not_in_training(run_experiment, tasks, hparam_non_das):
    overlap = {}
    for task in tasks:
        call = run_experiment(task, hparam_non_das=hparam_non_das)[0]
        train, evaluation = [
            {''.join(x) for batch in batches for pair in batch.pairs for x in (pair.base, pair.src)}
            for batches in (call.trainset, call.evalset)
        ]
        overlap[task] = len(train & evaluation)
    assert len(overlap) == 31
    assert not any(overlap.values()), overlap


@pytest.mark.parametrize("empty_in", ["trainset", "evalset"])
def test_regions_that_are_empty_in_some_examples_are_skipped(run_experiment, templates_dir, empty_in):
    (templates_dir / "custom.json").write_text(json.dumps({"optional_adverb": {
        "templates": ["The {noun}{adverb} {verb}"],
        "label": "noun",
        "labels": {"singular": ["is"], "plural": ["are"]},
        "variables": {
            "noun": {"singular": ["man", "dog", "boy", "actor"], "plural": ["men", "dogs", "boys", "actors"]},
            "adverb": [" often", " never", " always", " rarely", ""],
            "verb": ["ran", "slept", "left", "spoke", "ate"]
        },
        "held_out": {"adverb": [""]} if empty_in == "evalset" else {},
        "result_prepend_space": True
    }}))
    calls = run_experiment("custom/optional_adverb", steps=10)

    # the first example has an adverb, but some of the later ones don't
    adverbs = [pair.base[2] for batch in getattr(calls[0], empty_in) for pair in batch.pairs]
    assert calls[0].trainset[0].pairs[0].base[2] != "" and "" in adverbs
    assert {call.pos_i for call in calls} == {1, 3}
