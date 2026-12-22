"""Check how sentences are sampled and tokenized."""
import pytest
from tokenizers import Tokenizer, processors
from transformers import PreTrainedTokenizerFast

from data import Dataset, Pair, list_datasets


def load_tasks():
    return {task: Dataset.load_from(task) for task in list_datasets() if task.startswith(("syntaxgym/", "preposing_in_pp/"))}


@pytest.fixture
def bos_tokenizer(tokenizer):
    """A tokenizer that adds a BOS token, and whose offsets include leading spaces."""
    tok = Tokenizer.from_str(tokenizer.backend_tokenizer.to_str())
    tok.post_processor = processors.TemplateProcessing(
        single="<|endoftext|> $A", special_tokens=[("<|endoftext|>", tok.token_to_id("<|endoftext|>"))])
    return PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<|endoftext|>")


def aligned_text(spans, tokenizer):
    """Get the text of the tokens that were aligned to each span."""
    tokenized = Pair(spans, spans, "a", "b", " a", " b").tokenize(tokenizer)
    assert tokenized.alignment_base == tokenized.alignment_src
    return [
        tokenizer.decode(tokenized.base.input_ids[0][positions], clean_up_tokenization_spaces=False)
        for positions in tokenized.alignment_base
    ]


@pytest.mark.parametrize("name", ["tokenizer", "bos_tokenizer"])
def test_spans_align_with_their_tokens(name, request):
    tokenizer = request.getfixturevalue(name)
    for dataset in load_tasks().values():
        for _ in range(20):
            pair = dataset.sample_pair()
            assert aligned_text(pair.base, tokenizer) == pair.base
            assert aligned_text(pair.src, tokenizer) == pair.src


@pytest.mark.parametrize("name", ["tokenizer", "bos_tokenizer"])
def test_spans_align_when_tokenized_differently_on_their_own(name, request):
    tokenizer = request.getfixturevalue(name)

    # the space at the end of each span is in the first token of the next one
    spans = ["I know ", "that ", "the man ", "", "saw", "."]
    assert aligned_text(spans, tokenizer) == ["I know", " that", " the man", "", " saw", "."]

    # a span may only be a space
    spans = ["I know", " ", " that", " the man"]
    assert aligned_text(spans, tokenizer) == spans

    # a token that crosses a span boundary is in both spans
    assert len(tokenizer.tokenize(" that")) == 1
    assert aligned_text(["I know", " th", "at", " the man"], tokenizer) == ["I know", " that", " that", " the man"]
