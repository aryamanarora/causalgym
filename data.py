import json
from transformers import AutoTokenizer, AutoModel
import random
import torch
from collections import defaultdict, namedtuple
import json
import glob
from typing import Union
import re
from tqdm import tqdm

random.seed(42)
Tokenized = namedtuple("Tokenized", ["base", "src", "alignment_base", "alignment_src"])


class Pair:
    """
    A pair of sentences where all features except one are held constant.

    Each pair has a base sentence and a source sentence. These two sentences
    have different "types" (the value of the differing feature) and different
    "labels" (expected continuation of the sentence).
    """

    base: list[str]
    src: list[str]
    base_type: str
    src_type: str
    base_label: str
    src_label: str


    def __init__(self, base: list[str], src: list[str], base_type: str, src_type: str, base_label: str, src_label: str):
        self.base = base
        self.src = src
        self.base_type = base_type
        self.src_type = src_type
        self.base_label = base_label
        self.src_label = src_label
    

    def tokenize(self, tokenizer: AutoTokenizer, device: str="cpu") -> Tokenized:
        """Tokenize the pair and produce alignments."""
        base_tok, alignment_base = self._tokenize_spans(self.base, tokenizer)
        src_tok, alignment_src = self._tokenize_spans(self.src, tokenizer)
        return Tokenized(base=base_tok.to(device), src=src_tok.to(device), alignment_base=alignment_base, alignment_src=alignment_src)


    @staticmethod
    def _tokenize_spans(spans: list[str], tokenizer: AutoTokenizer) -> tuple[dict, list[list[int]]]:
        """
        Tokenize a sentence and find which of its tokens make up each span.

        This can't be done by tokenizing each span on its own, since that may not give the same tokens
        as the full sentence (e.g. if a span ends in a space, or if the tokenizer adds a BOS token).
        """
        text = ''.join(spans)
        tok = tokenizer(text, return_tensors="pt", padding=True, return_offsets_mapping=True)

        # get the characters in each token, ignoring any spaces around a word since those may be from
        # another span (offsets of a token that is only spaces may be empty, so use its last space)
        token_chars = []
        for start, end in tok.pop("offset_mapping")[0].tolist():
            word = text[start:end].strip()
            start = text.index(word, start) if word else end - 1
            token_chars.append((start, start + max(len(word), 1)))

        # a token that crosses a span boundary is part of both spans
        alignment, span_end = [], 0
        for span in spans:
            span_start, span_end = span_end, span_end + len(span)
            alignment.append([
                i for i, (start, end) in enumerate(token_chars)
                if max(start, span_start) < min(end, span_end)
            ])
        return tok, alignment


    def swap(self) -> "Pair":
        """Swap the base and src sentences."""
        return Pair(self.src, self.base, self.src_type, self.base_type, self.src_label, self.base_label)

    
    def __repr__(self):
        return f"Pair('{self.base}' > '{self.base_label}', '{self.src}' > '{self.src_label}', {self.base_type}, {self.src_type})"


class Batch:
    """
    A Batch is a collection of Pairs that have been tokenized and padded.
    The messy part is figuring out where to do interventions, so a Batch
    encapsulates the functions for computing pos_i for the intervention
    at inference time, using the tokenized pair and alignments.
    """

    def __init__(self, pairs: list[Pair], tokenizer: AutoTokenizer, device: str="cpu"):
        self.pairs = pairs

        # tokenize base and src
        tokenized = [pair.tokenize(tokenizer, device) for pair in pairs]
        max_len = max([max(x.base.input_ids.shape[-1], x.src.input_ids.shape[-1]) for x in tokenized])
        self.base = self._stack_and_pad([x.base for x in tokenized], max_len=max_len)
        self.src = self._stack_and_pad([x.src for x in tokenized], max_len=max_len)
        self.alignment_base = [x.alignment_base for x in tokenized]
        self.alignment_src = [x.alignment_src for x in tokenized]
        
        # labels
        self.base_labels = torch.LongTensor([tokenizer.encode(pair.base_label)[0] for pair in pairs]).to(device)
        self.src_labels = torch.LongTensor([tokenizer.encode(pair.src_label)[0] for pair in pairs]).to(device)
        self.base_types = [pair.base_type for pair in pairs]
        self.src_types = [pair.src_type for pair in pairs]
        self.cached_pos = {}
    
    
    def _pos_bounds(self, span1: list[int], span2: list[int]) -> list[int]:
        """Compute the bounds of a span."""
        if self.pos_strategy == "first":
            return span1[:1], span2[:1]
        elif self.pos_strategy == "last":
            return span1[-1:], span2[-1:]
        elif self.pos_strategy == "all":
            return span1, span2
    

    def compute_pos(self, strategy: str) -> torch.LongTensor:
        """Compute pos alignments as tensors."""
        # shape of alignment: [batch_size, 2, num_spans, tokens_in_span]
        # not a proper tensor though! tokens_in_span is variable, rest is constant
        if strategy in self.cached_pos:
            return self.cached_pos[strategy]
        self.pos_strategy = strategy
        assert self.pos_strategy in ["first", "last", "all"]
        rets_base, rets_src = [], []
        for batch_i in range(len(self.pairs)):
            ret_base, ret_src = [], []
            for span_i in range(len(self.alignment_src[batch_i])):
                # skip null alignments
                if len(self.alignment_base[batch_i][span_i]) == 0 or len(self.alignment_src[batch_i][span_i]) == 0:
                    ret_base.append([-1])
                    ret_src.append([-1])
                else:
                    bounds = self._pos_bounds(self.alignment_base[batch_i][span_i], self.alignment_src[batch_i][span_i])
                    ret_base.append(bounds[0])
                    ret_src.append(bounds[1])
            rets_base.append(ret_base)
            rets_src.append(ret_src)
        
        # shape: [2, batch_size, length, max tokens in span]
        # dim 0 -> src, base (the intervention code wants src first)
        ret = [rets_src, rets_base]

        # pad to the longest span in the batch by repeating the last token
        for span_i in range(len(rets_src[0])):
            spans = [x[span_i] for rets in ret for x in rets]
            max_len = max(len(span) for span in spans)
            for rets in ret:
                for x in rets:
                    x[span_i] = x[span_i] + [x[span_i][-1]] * (max_len - len(x[span_i]))
        self.cached_pos[strategy] = ret
        return ret


    def _stack_and_pad(self, input_list: dict, pad_token: int=0, max_len: int=100) -> dict:
        """Stack and pad a list of tensors outputs from a tokenizer."""
        input_ids = torch.stack([torch.nn.functional.pad(x.input_ids[0], (0, max_len - x.input_ids.shape[-1]), mode='constant', value=pad_token) for x in input_list])
        attention_mask = torch.stack([torch.nn.functional.pad(x.attention_mask[0], (0, max_len - x.attention_mask.shape[-1]), mode='constant', value=0) for x in input_list])
        return {"input_ids": input_ids, "attention_mask": attention_mask}


    def __repr__(self):
        return f"Batch({len(self.pairs)} pairs)\n" + "\n".join([f"  {pair}" for pair in self.pairs])


class Dataset:
    """
    A Dataset is a template for generating minimal pairs that is loaded
    from a JSON specification.

    We importantly want examples generated from a dataset to include token-
    level alignments.
    """

    templates: list[str]
    label_vars: list[str]
    labels: dict[str, list[str]]
    variables: dict[str, Union[list[str], dict[str, list[str]]]]
    result_prepend_space: bool


    def __init__(self, data: dict):
        # load basics
        self.templates = data["templates"]
        self.template = [x for x in re.split(r"(?<=\})|(?= \{)|(?<! )(?=\{)", '<|endoftext|>' + random.choice(self.templates)) if x != '']
        self.label_vars = data["label"] if isinstance(data["label"], list) else [data["label"]]
        self.labels = data["labels"]
        self.types = list(self.labels.keys())
        self.variables = data["variables"]

        # some templates have so few distinct sentences of a type that a trainset uses all of them, so
        # to get a disjoint evalset we need to hold out some values of a variable from training
        self.held_out = data.get("held_out", {})
        for var, values in self.held_out.items():
            assert var not in self.label_vars and '.' not in var, f"Holding out values of {var} is not supported"
            assert set(values) < set(self.variables[var]), f"Held out values of {var} should be some of its values"

        # split template into spans and find variables
        self.vars_per_span, self.span_names = [], []
        self.first_var_pos = None
        for token_i in range(len(self.template)):
            var = re.findall(r"\{(.+?)\}", self.template[token_i])
            if len(var) > 0 and self.first_var_pos is None:
                if var[0] in self.label_vars:
                    self.first_var_pos = token_i
            self.vars_per_span.append(var)
            self.span_names.append("{" + var[0] + "}" if len(var) == 1 else self.template[token_i].replace(' ', '_'))

        # other stuff
        length = {}
        for var in self.variables:
            if '.' in var:
                head_var = var.split('.')[0]
                if head_var not in length:
                    length[head_var] = len(self.variables[var])
                else:
                    assert length[head_var] == len(self.variables[var]), f"Variable {var} has length {len(self.variables[var])} but {head_var} has length {length[head_var]}"
        self.result_prepend_space = data["result_prepend_space"]
    

    @classmethod
    def load_from(self, template: str) -> "Dataset":
        """Load a Dataset from a json template."""
        template_file, template_name = template.split('/')
        if template_name.endswith("_inverted"):
            template_name = template_name[:-len("_inverted")]
        data = json.load(open(f"data/templates/{template_file}.json", "r"))
        return Dataset(data[template_name])
    

    @property
    def length(self) -> int:
        return len(self.template)
    

    def _get_values(self, var: str, split: Union[str, None]) -> list[str]:
        """Get the values that a (non-label) variable can take in a split."""
        if split is None or var not in self.held_out:
            return self.variables[var]
        return [x for x in self.variables[var] if (x in self.held_out[var]) == (split == "eval")]


    def sample_pair(self, split: Union[str, None]=None) -> Pair:
        """Sample a minimal pair from the dataset (optionally, only from the "train" or "eval" split)."""
        assert split in [None, "train", "eval"]

        # pick types (should differ)
        base_type = random.choice(self.types)
        src_type = base_type
        while src_type == base_type:
            src_type = random.choice(self.types)

        # make template
        base, src = self.template[:], self.template[:]

        # go token by token
        stored_choices = {}
        for token_i in range(len(self.template)):
            var = self.vars_per_span[token_i]
            if len(var) == 0: continue
            var = var[0]
            var_temp = '{' + var + '}'

            # set label vars (different)
            if var in self.label_vars:
                base_choice = random.choice(self.variables[var][base_type])
                src_choice = random.choice(self.variables[var][src_type])
                base[token_i] = base[token_i].replace(var_temp, base_choice)
                src[token_i] = src[token_i].replace(var_temp, src_choice)
            # set other vars (same for both)
            elif '.' in var:
                head_var = var.split('.')[0]
                if head_var not in stored_choices:
                    stored_choices[head_var] = random.randint(0, len(self.variables[var]) - 1)
                base[token_i] = base[token_i].replace(var_temp, self.variables[var][stored_choices[head_var]])
                src[token_i] = src[token_i].replace(var_temp, self.variables[var][stored_choices[head_var]])
            else:
                choice = random.choice(self._get_values(var, split))
                base[token_i] = base[token_i].replace(var_temp, choice)
                src[token_i] = src[token_i].replace(var_temp, choice)
        
        # get continuations
        base_label = random.choice(self.labels[base_type])
        src_label = random.choice(self.labels[src_type])
        if self.result_prepend_space:
            base_label = " " + base_label
            src_label = " " + src_label

        return Pair(base, src, base_type, src_type, base_label, src_label)
    

    def _sample_new_pair(self, discard: set[str]=set(), split: Union[str, None]=None) -> Pair:
        """Sample a minimal pair from the dataset where neither sentence is in the discard set."""
        for _ in range(10000):
            pair = self.sample_pair(split)
            # check src too, since sample_batch also adds the pair with base and src swapped
            if ''.join(pair.base) not in discard and ''.join(pair.src) not in discard:
                return pair
        raise ValueError(
            "Could not sample a pair that is not in the discard set. If the template has too few distinct "
            "sentences for both a trainset of this size and an evalset, specify held_out values for it.")


    @torch.no_grad()
    def _sample_doable_pair(self, model: AutoModel, tokenizer: AutoTokenizer, device: str="cpu", discard: set[str]=set(), split: Union[str, None]=None) -> Pair:
        """Sample a minimal pair from the dataset that is correctly labelled by a model."""

        # keep resampling until we get a pair that is correctly labelled
        correct, ct = False, 0
        while not correct:
            pair = self._sample_new_pair(discard, split)
            base = tokenizer(''.join(pair.base), return_tensors="pt").to(device)
            src = tokenizer(''.join(pair.src), return_tensors="pt").to(device)
            base_logits = model(**base).logits[0, -1]
            src_logits = model(**src).logits[0, -1]
            base_label = tokenizer.encode(pair.base_label)[0]
            src_label = tokenizer.encode(pair.src_label)[0]
            if base_logits[base_label] > base_logits[src_label] and src_logits[src_label] > src_logits[base_label]:
                correct = True
            ct += 1
            if ct == 20 and not correct:
                print("WARNING: could not find a doable pair after 20 iterations")
                print("Using a random pair instead")
                break
            
        return pair


    def sample_batch(
            self, tokenizer: AutoTokenizer, batch_size: int, device: str="cpu",
            model: Union[AutoModel, None]=None, discard: set[str]=set(),
            manipulate: Union[str, None]=None, split: Union[str, None]=None) -> Batch:
        """Sample a batch of minimal pairs from the dataset."""

        # get the pairs
        if model is None:
            pairs = [self._sample_new_pair(discard, split) for _ in range(batch_size // 2)]
        else:
            pairs = [
                self._sample_doable_pair(model, tokenizer, device, discard, split)
                for _ in range(batch_size // 2)
            ]

        # control tasks
        if manipulate == "invert":
            for i in range(len(pairs)):
                pairs[i].base_label, pairs[i].src_label = pairs[i].src_label, pairs[i].base_label
        elif manipulate == "dog-give":
            for i in range(len(pairs)):
                pairs[i].base_label = " dog" if pairs[i].base_type == self.types[0] else " give"
                pairs[i].src_label = " dog" if pairs[i].src_type == self.types[0] else " give"
        elif manipulate == "random":
            for i in range(len(pairs)):
                if random.random() < 0.5:
                    pairs[i].base_label, pairs[i].src_label = pairs[i].src_label, pairs[i].base_label
                    pairs[i].base_type, pairs[i].src_type = pairs[i].src_type, pairs[i].base_type
        
        # add flipped pairs
        for i in range(batch_size // 2):
            pairs.append(pairs[i].swap())
        
        # make batch
        return Batch(pairs, tokenizer, device)


    def sample_batches(
            self, tokenizer: AutoTokenizer, batch_size: int, num_batches: int,
            device: str="cpu", seed: int=42, model: Union[AutoModel, None]=None,
            discard: set[str]=set(), manipulate: Union[str, None]=None,
            split: Union[str, None]=None) -> list[Batch]:
        """Sample a list of batches of minimal pairs from the dataset."""
        random.seed(seed)
        return [self.sample_batch(tokenizer, batch_size, device, model, discard, manipulate, split) for _ in range(num_batches)]


def load_from_syntaxgym():
    for suite_file in glob.glob("data/test_suites/gss_subord_pp.json"):
        print(suite_file.split('/')[-1])
        with open(suite_file, "r") as f:
            suite = json.load(f)
        if "items" not in suite:
            continue
        print(len(suite["items"]))

        region_numbers = defaultdict(list)
        for i, item in enumerate(suite["items"]):
            for condition in item["conditions"]:
                for region in condition["regions"]:
                    region_numbers[f"{condition['condition_name']}_{region['region_number']}"].append(region["content"])

        for key in region_numbers:
            print(key, json.dumps(region_numbers[key]))


def list_datasets() -> list[str]:
    """List all available datasets."""
    datasets = []
    for template_file in glob.glob("data/templates/*.json"):
        name = template_file.split("/")[-1].split(".json")[0]
        with open(template_file, "r") as f:
            data = json.load(f)
            datasets.extend([name + "/" + x for x in data.keys()])
    return datasets


def convert_to_huggingface_format():
    """Generate dataset files for HuggingFace upload."""
    tokenizer = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m")
    tokenizer.pad_token = tokenizer.eos_token
    datasets = [x for x in list_datasets() if x.startswith("syntaxgym/")]
    all_data = defaultdict(list)
    for dataset in tqdm(datasets):
        data = Dataset.load_from(dataset)
        
        # sample trainset
        trainset = data.sample_batches(tokenizer, 4, 100, "cpu", seed=42, manipulate=None, split="train")
        discard = set()
        for batch in trainset:
            for pair in batch.pairs:
                discard.add(''.join(pair.base))
        
        # dev + test exclude trainset
        devset = data.sample_batches(tokenizer, 4, 25, "cpu", seed=420, manipulate=None, discard=discard, split="eval")
        testset = data.sample_batches(tokenizer, 4, 25, "cpu", seed=1, manipulate=None, discard=discard, split="eval")

        # get pairs from each batch
        groups = {"train": trainset, "dev": devset, "test": testset}
        for split, batches in groups.items():
            pairs = [pair for batch in batches for pair in batch.pairs]
            all_data[split].extend([{
                "base": pair.base,
                "src": pair.src,
                "base_type": pair.base_type,
                "src_type": pair.src_type,
                "base_label": pair.base_label,
                "src_label": pair.src_label,
                "task": dataset.split('/')[1]
            } for pair in pairs])
    
    # dump
    for split in all_data:
        with open(f"data/huggingface/{split}.json", "w") as f:
            json.dump(all_data[split], f, indent=2)


if __name__ == "__main__":
    convert_to_huggingface_format()