"""Fast, robust OpenIE for biomedical abstracts with a local Hugging Face model.

Differences from ``TransformersOfflineOpenIE``:

* One model call per passage: the model writes the entity list and then the triples in
  the same JSON object, instead of running NER and triple extraction as two passes.
* Plain batched ``generate`` with left padding, sorted by length, instead of ``outlines``
  constrained decoding, which spends CPU time on every generated token.
* A biomedical one-shot example instead of the Wikipedia (Radio City) example.
* Tolerant parsing: code fences, truncated JSON and stray text are repaired where
  possible, and passages that still yield no triples are retried once.
* fp16 on GPUs without bf16 support (Kaggle T4/P100), and the batch is halved on CUDA OOM.
"""

import json
import re
import time
from typing import Dict, List, Optional, Sequence, Tuple

from ..utils.llm_utils import fix_broken_generated_json

EXTRACTION_SYSTEM_PROMPT = """You are a biomedical information extraction system. Read a passage from a scientific abstract and build a small knowledge graph from it.

Return ONLY a JSON object with two keys:
- "named_entities": the biomedical entities in the passage: diseases, symptoms, drugs and chemicals, genes and proteins, cells, tissues and anatomy, organisms, procedures and interventions, study populations, measurements and outcomes.
- "triples": factual [subject, relation, object] triples stated in the passage, about findings, methods, populations and measured effects.

Rules:
- Every triple has exactly three non-empty strings and contains at least one, preferably two, of the named entities.
- Use the wording of the passage. When the passage defines an abbreviation, write the full name (for example "type 2 diabetes mellitus", not "T2DM").
- Replace pronouns with the entity they refer to.
- Keep relations short (a verb phrase such as "reduced", "is associated with", "was measured by").
- Only extract what the passage states. Do not add outside knowledge or conclusions the passage does not make.
- Extract at most {max_triples} triples, most important findings first."""

EXAMPLE_PASSAGE = """Metformin is the first-line drug for type 2 diabetes mellitus (T2DM), but its effect on cognitive decline in older adults is unclear.

We conducted a retrospective cohort study of 1,240 patients aged 65 years or older with T2DM. Cognitive function was assessed with the Mini-Mental State Examination (MMSE) at baseline and after 4 years.

Metformin users had a slower decline in MMSE scores than non-users (adjusted difference 0.8 points; P = 0.01). The association was stronger in carriers of the APOE4 allele."""

EXAMPLE_OUTPUT = {
    "named_entities": [
        "metformin", "type 2 diabetes mellitus", "cognitive decline", "older adults",
        "retrospective cohort study", "Mini-Mental State Examination", "MMSE score", "APOE4 allele",
    ],
    "triples": [
        ["metformin", "is first-line drug for", "type 2 diabetes mellitus"],
        ["retrospective cohort study", "included", "1,240 patients with type 2 diabetes mellitus"],
        ["1,240 patients with type 2 diabetes mellitus", "were aged", "65 years or older"],
        ["cognitive function", "was assessed with", "Mini-Mental State Examination"],
        ["metformin users", "had slower decline in", "MMSE score"],
        ["metformin use", "is associated with slower", "cognitive decline"],
        ["metformin effect on cognitive decline", "was stronger in", "carriers of the APOE4 allele"],
    ],
}

PROMPT_SCHEMA_VERSION = "biomed_joint_v1"


def build_messages(passage: str, max_triples: int = 20) -> List[Dict[str, str]]:
    """Chat messages for one passage: system rules, one worked example, then the passage."""
    return [
        {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT.format(max_triples=max_triples)},
        {"role": "user", "content": EXAMPLE_PASSAGE},
        {"role": "assistant", "content": json.dumps(EXAMPLE_OUTPUT, ensure_ascii=False)},
        {"role": "user", "content": passage},
    ]


_FENCE_RE = re.compile(r"```(?:json)?", re.IGNORECASE)
_STRING = r'"((?:[^"\\]|\\.)*)"'
_TRIPLE_RE = re.compile(r"\[\s*" + _STRING + r"\s*,\s*" + _STRING + r"\s*,\s*" + _STRING + r"\s*\]")
_ENTITY_BLOCK_RE = re.compile(r'"named_entities"\s*:\s*\[(.*?)(?:\]|$)', re.DOTALL)
_STRING_RE = re.compile(_STRING)


def _unescape(value: str) -> str:
    try:
        return json.loads(f'"{value}"')
    except json.JSONDecodeError:
        return value


def _clean_entities(values) -> List[str]:
    seen, cleaned = set(), []
    for value in values if isinstance(values, list) else []:
        if not isinstance(value, str):
            continue
        value = " ".join(value.split())
        key = value.casefold()
        if value and key not in seen:
            seen.add(key)
            cleaned.append(value)
    return cleaned


def _clean_triples(values) -> List[List[str]]:
    seen, cleaned = set(), []
    for triple in values if isinstance(values, list) else []:
        if not isinstance(triple, (list, tuple)) or len(triple) != 3:
            continue
        if not all(isinstance(part, (str, int, float)) for part in triple):
            continue
        triple = [" ".join(str(part).split()) for part in triple]
        if not all(triple) or triple[0].casefold() == triple[2].casefold():
            continue
        key = tuple(part.casefold() for part in triple)
        if key not in seen:
            seen.add(key)
            cleaned.append(triple)
    return cleaned


def parse_extraction(text: str) -> Tuple[List[str], List[List[str]], str]:
    """Parse model output into (entities, triples, how).

    ``how`` is "json" when the output was valid JSON, "repaired" when truncated or
    malformed JSON had to be fixed or salvaged with regular expressions, and "failed"
    when nothing usable was found.
    """
    text = _FENCE_RE.sub("", text or "").strip()
    start = text.find("{")
    candidate = text[start:] if start != -1 else text

    payload, how = None, "failed"
    end = candidate.rfind("}")
    if end != -1:
        try:
            payload, how = json.loads(candidate[: end + 1]), "json"
        except json.JSONDecodeError:
            payload = None
    if payload is None and start != -1:
        try:
            payload, how = json.loads(fix_broken_generated_json(candidate)), "repaired"
        except (json.JSONDecodeError, ValueError, IndexError):
            payload = None

    if isinstance(payload, dict):
        entities = _clean_entities(payload.get("named_entities", []))
        triples = _clean_triples(payload.get("triples", []))
    else:
        entities, triples = [], []

    if not triples:
        # Salvage complete triples from text that is not valid JSON.
        salvaged = [[_unescape(part) for part in match] for match in _TRIPLE_RE.findall(candidate)]
        triples = _clean_triples(salvaged)
        if triples:
            how = "repaired"
    if not entities:
        block = _ENTITY_BLOCK_RE.search(candidate)
        if block:
            entities = _clean_entities([_unescape(value) for value in _STRING_RE.findall(block.group(1))])

    if not entities and triples:
        entities = _clean_entities([part for triple in triples for part in (triple[0], triple[2])])
    if not triples:
        how = "failed"
    return entities, triples, how


def resolve_torch_dtype(dtype: str, device: str):
    import torch

    if dtype == "auto":
        if device.startswith("cuda") and torch.cuda.is_available():
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.float32
    return {"float16": torch.float16, "fp16": torch.float16, "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16, "float32": torch.float32, "fp32": torch.float32}[dtype]


class HFBatchedExtractor:
    """Batched biomedical triple extraction with a local causal LM."""

    def __init__(
        self,
        model_name: str,
        device: str = "cuda:0",
        dtype: str = "auto",
        batch_size: int = 16,
        max_new_tokens: int = 768,
        max_triples: int = 20,
        load_in_4bit: bool = False,
        model=None,
        tokenizer=None,
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.max_new_tokens = max_new_tokens
        self.max_triples = max_triples

        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        if model is not None:
            self.model = model
        else:
            kwargs = {"torch_dtype": resolve_torch_dtype(dtype, device)}
            if load_in_4bit:
                from transformers import BitsAndBytesConfig

                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_compute_dtype=kwargs["torch_dtype"], bnb_4bit_quant_type="nf4"
                )
            kwargs["device_map"] = {"": device}
            self.model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        self.model.eval()

        eos = self.model.generation_config.eos_token_id
        eos = eos if isinstance(eos, list) else [eos]
        eos = [token for token in eos if token is not None]
        if self.tokenizer.eos_token_id is not None and self.tokenizer.eos_token_id not in eos:
            eos.append(self.tokenizer.eos_token_id)
        self.eos_token_ids = eos
        self._torch = torch

    def _prompt(self, passage: str) -> str:
        return self.tokenizer.apply_chat_template(
            build_messages(passage, self.max_triples), tokenize=False, add_generation_prompt=True
        )

    def _generate(self, prompts: List[str], max_new_tokens: int, sample: bool) -> List[Tuple[str, bool]]:
        torch = self._torch
        encoded = self.tokenizer(
            prompts, return_tensors="pt", padding=True, add_special_tokens=False,
        ).to(self.model.device)
        generation_kwargs = dict(
            max_new_tokens=max_new_tokens,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.eos_token_ids,
            repetition_penalty=1.0,
        )
        if sample:
            generation_kwargs.update(do_sample=True, temperature=0.7, top_p=0.9, top_k=50)
        else:
            generation_kwargs.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        with torch.inference_mode():
            output = self.model.generate(**encoded, **generation_kwargs)
        generated = output[:, encoded["input_ids"].shape[1]:].tolist()
        results = []
        for row in generated:
            finished = any(token in self.eos_token_ids for token in row)
            results.append((self.tokenizer.decode(row, skip_special_tokens=True), finished))
        return results

    def _generate_adaptive(self, prompts: List[str], max_new_tokens: int, sample: bool) -> List[Tuple[str, bool]]:
        """Generate in chunks of ``self.batch_size``, halving the batch on CUDA out-of-memory."""
        torch = self._torch
        results: List[Tuple[str, bool]] = []
        position = 0
        while position < len(prompts):
            size = min(self.batch_size, len(prompts) - position)
            try:
                results.extend(self._generate(prompts[position:position + size], max_new_tokens, sample))
                position += size
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if self.batch_size == 1:
                    raise
                self.batch_size = max(1, self.batch_size // 2)
                print(f"[openie] CUDA out of memory; batch size reduced to {self.batch_size}", flush=True)
        return results

    def extract(self, passages: Sequence[str]) -> List[Dict]:
        """Extract entities and triples for each passage, in the input order."""
        started = time.time()
        prompts = [self._prompt(passage) for passage in passages]
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]), reverse=True)
        outputs = self._generate_adaptive([prompts[i] for i in order], self.max_new_tokens, sample=False)

        results: List[Optional[Dict]] = [None] * len(passages)
        retry: List[int] = []
        for i, (text, finished) in zip(order, outputs):
            entities, triples, how = parse_extraction(text)
            results[i] = {"entities": entities, "triples": triples, "parse": how, "finished": finished,
                          "attempts": 1, "raw": text}
            if not triples:
                retry.append(i)

        # One retry for passages without triples: more room if the output was cut off,
        # otherwise a sampled attempt in case greedy decoding got stuck.
        if retry:
            truncated = [i for i in retry if not results[i]["finished"]]
            stuck = [i for i in retry if results[i]["finished"]]
            for group, tokens, sample in ((truncated, self.max_new_tokens * 2, False), (stuck, self.max_new_tokens, True)):
                if not group:
                    continue
                again = self._generate_adaptive([prompts[i] for i in group], tokens, sample)
                for i, (text, finished) in zip(group, again):
                    entities, triples, how = parse_extraction(text)
                    if triples:
                        results[i] = {"entities": entities, "triples": triples, "parse": how,
                                      "finished": finished, "attempts": 2, "raw": text}
                    else:
                        results[i]["attempts"] = 2

        elapsed = time.time() - started
        for result in results:
            result["status"] = (
                "empty" if not result["triples"]
                else "truncated" if not result["finished"]
                else "ok"
            )
            result["seconds_per_passage"] = round(elapsed / max(1, len(passages)), 3)
        return results


def extractor_identity(extractor: "HFBatchedExtractor") -> Dict[str, object]:
    """Settings that define how triples were produced, stored with every output row."""
    return {
        "model": extractor.model_name,
        "prompt_schema": PROMPT_SCHEMA_VERSION,
        "max_triples": extractor.max_triples,
        "max_new_tokens": extractor.max_new_tokens,
    }

