"""Fixtures for running the pipeline offline: a tiny random model, and a tokenizer like Pythia's."""
import json
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM, PreTrainedTokenizerFast

from data import list_datasets

TEMPLATES = Path(__file__).parent.parent / "data" / "templates"


@pytest.fixture(autouse=True)
def templates_dir(tmp_path, monkeypatch):
    """Work in a temporary directory, since das.py creates and clears folders when imported."""
    templates = tmp_path / "data" / "templates"
    templates.mkdir(parents=True)
    for file in TEMPLATES.glob("*.json"):
        (templates / file.name).symlink_to(file)
    monkeypatch.chdir(tmp_path)
    return templates


@pytest.fixture
def tasks(templates_dir):
    """The names of all tasks (the other template files are in an older format)."""
    return [x for x in list_datasets() if x.startswith(("syntaxgym/", "preposing_in_pp/"))]


@pytest.fixture(scope="session")
def tokenizer():
    """A byte-level BPE tokenizer. Its vocab is small, so many words are split into several tokens."""
    def strings(x):
        if isinstance(x, str):
            yield " " + x
        elif isinstance(x, (list, dict)):
            for y in (x.values() if isinstance(x, dict) else x):
                yield from strings(y)

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.post_processor = processors.ByteLevel(trim_offsets=True)
    tok.train_from_iterator(
        strings(json.loads((TEMPLATES / "syntaxgym.json").read_text())),
        trainers.BpeTrainer(vocab_size=700, special_tokens=["<|endoftext|>"], show_progress=False,
                            initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    return PreTrainedTokenizerFast(
        tokenizer_object=tok, bos_token="<|endoftext|>", eos_token="<|endoftext|>", pad_token="<|endoftext|>",
        model_input_names=["input_ids", "attention_mask"])


@pytest.fixture(scope="session")
def model(tokenizer):
    torch.manual_seed(0)
    return GPTNeoXForCausalLM(GPTNeoXConfig(
        vocab_size=len(tokenizer), hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
        intermediate_size=64, max_position_embeddings=128)).eval()
