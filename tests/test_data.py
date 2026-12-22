"""Check how sentences are sampled and tokenized."""
import pytest
from tokenizers import Tokenizer, processors
from transformers import PreTrainedTokenizerFast

from data import Dataset, Pair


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
def test_spans_align_with_their_tokens(name, tasks, request):
    tokenizer = request.getfixturevalue(name)
    for task in tasks:
        dataset = Dataset.load_from(task)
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


def sentences(batches):
    return {''.join(x) for batch in batches for pair in batch.pairs for x in (pair.base, pair.src)}


def test_doable_pairs_are_not_in_discard(tokenizer, model):
    dataset = Dataset.load_from("syntaxgym/cleft")
    trainset = dataset.sample_batches(tokenizer, 4, 100, split="train")
    evalset = dataset.sample_batches(tokenizer, 4, 10, model=model, discard=sentences(trainset), split="eval")
    assert not sentences(trainset) & sentences(evalset)


def test_sampling_fails_if_all_sentences_are_in_discard(tokenizer):
    # without held out values, trainset has all 25 of the pseudo-cleft sentences
    dataset = Dataset.load_from("syntaxgym/cleft")
    trainset = dataset.sample_batches(tokenizer, 4, 100)
    with pytest.raises(ValueError, match="held_out"):
        dataset.sample_batches(tokenizer, 4, 1, discard=sentences(trainset))
