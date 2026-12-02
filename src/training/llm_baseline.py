"""Zero-shot and few-shot baseline with a code LLM (adviser item D3).

The model gets the function and the list of candidate CWE types and answers with one CWE. Nothing is trained.
Few-shot examples come only from the labeled training functions of one label budget and seed.
The 'mock' backend answers without any model and is used for local tests.
The real backend has not been run: it needs a GPU with enough memory.
"""

import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics, paths, runs, sources, storage

CWE_PATTERN = re.compile(r"CWE[-_ ]?(\d+)", re.IGNORECASE)


def cwe_names():
    table = pd.read_csv(paths.ROOT / "results" / "data_quality" / "cwe_label_dictionary.csv", keep_default_na=False)
    column = next(c for c in table.columns if c.lower() in ("name", "cwe_name"))
    key = next(c for c in table.columns if c.lower() in ("cwe", "cwe_id", "label"))
    return dict(zip(table[key], table[column]))


def build_prompt(code, classes, names, examples=(), max_code_characters=6000):
    listing = "\n".join(f"{c}: {names.get(c, '')}" for c in classes)
    parts = [
        "You classify the type of the vulnerability in a C or C++ function.",
        "The function is known to be vulnerable. Choose exactly one CWE from this list:",
        listing,
        "Answer with the CWE identifier only, for example CWE-20.",
    ]
    for example_code, label in examples:
        parts.append(f"Function:\n```c\n{example_code[:max_code_characters // 4]}\n```\nAnswer: {label}")
    parts.append(f"Function:\n```c\n{code[:max_code_characters]}\n```\nAnswer:")
    return "\n\n".join(parts)


def parse_answer(text, classes):
    """The first CWE in the answer that is in the candidate list, or 'unparsed'."""
    allowed = set(classes)
    for number in CWE_PATTERN.findall(text):
        if f"CWE-{int(number)}" in allowed:
            return f"CWE-{int(number)}"
    return "unparsed"


def choose_examples(protocol, config, codes_for):
    """`shots` training functions from the labeled set: one each from the most frequent classes."""
    shots = config.get("shots", 0)
    if not shots:
        return []
    labeled, _ = protocol.split(config["label_fraction"], config["seed"])
    order = protocol.train_counts.sort_values(ascending=False, kind="stable").index[:shots]
    rows = pd.concat([labeled[labeled.label == label].iloc[:1] for label in order])
    codes = codes_for(rows)
    return [(codes[c], label) for c, label in zip(rows.code_id, rows.label)]


class MockBackend:
    def __init__(self, classes):
        self.classes = classes

    def generate(self, prompts):
        return [f"The answer is {self.classes[len(p) % len(self.classes)]}." for p in prompts]


def llm_cache_dir():
    """Where the LLM weights are stored. On a Pod this is on the container disk, which keeps the volume free."""
    return os.environ.get("PROJECT_LLM_CACHE") or None


def preflight(llm):
    """Refuse to start a download or a load that cannot work."""
    import torch

    if not llm.get("revision"):
        raise ValueError("The LLM revision is not pinned")
    if not torch.cuda.is_available():
        raise RuntimeError("The LLM baseline needs a GPU")
    memory = torch.cuda.get_device_properties(0).total_memory / 2**30
    needed = llm.get("minimum_gpu_gib", 22)
    if memory < needed:
        raise RuntimeError(f"The LLM needs a GPU with at least {needed} GiB; this one has {memory:.1f} GiB")
    target = llm_cache_dir() or os.environ.get("HF_HOME") or str(Path.home() / ".cache" / "huggingface")
    cached = storage.folder_bytes(target) / storage.GB if Path(target).exists() else 0
    if cached < storage.LLM_WEIGHTS_GB:
        storage.require(target, storage.LLM_WEIGHTS_GB - cached, 2.0, "the LLM download")


class TransformersBackend:
    def __init__(self, name, revision, max_new_tokens=12):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.max_new_tokens = max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(name, revision=revision, padding_side="left", cache_dir=llm_cache_dir())
        self.model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=torch.bfloat16, device_map="cuda", cache_dir=llm_cache_dir()).eval()

    def generate(self, prompts):
        texts = [self.tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in prompts]
        batch = self.tokenizer(texts, return_tensors="pt", padding=True).to(self.model.device)
        with self.torch.inference_mode():
            output = self.model.generate(**batch, max_new_tokens=self.max_new_tokens, do_sample=False, pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id)
        return self.tokenizer.batch_decode(output[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)

    def free(self):
        self.torch.cuda.empty_cache()


def generate_fitting(backend, prompts):
    """Answers for `prompts`. A batch that does not fit in GPU memory is split in two."""
    try:
        return backend.generate(prompts)
    except RuntimeError as error:
        # On a MIG device PyTorch reports a full memory as an internal NVML assert.
        if len(prompts) == 1 or not any(t in str(error) for t in ("out of memory", "NVML_SUCCESS")):
            raise
    # Outside the except block, so that the memory held by the failed call is released.
    getattr(backend, "free", lambda: None)()
    middle = len(prompts) // 2
    print(f"A batch of {len(prompts)} prompts did not fit in GPU memory; splitting it", flush=True)
    return generate_fitting(backend, prompts[:middle]) + generate_fitting(backend, prompts[middle:])


def execute(config, protocol, folder, fingerprint, codes_for=sources.codes_for):
    from .run import finish

    folder.mkdir(parents=True, exist_ok=True)
    (folder / "done.json").unlink(missing_ok=True)
    started = time.time()
    names = cwe_names()
    test = protocol.functions[protocol.functions.role.isin(["test", "extra_test"])].reset_index(drop=True)
    codes = codes_for(test)
    examples = choose_examples(protocol, config, codes_for)
    llm = config["llm"]
    if llm["name"] != "mock":
        preflight(llm)
    backend = MockBackend(protocol.classes) if llm["name"] == "mock" else TransformersBackend(llm["name"], llm["revision"])

    # Answers are saved in parts, so that an interrupted run continues where it stopped.
    answers_path = folder / "answers.csv"
    done = pd.read_csv(answers_path, keep_default_na=False) if answers_path.exists() else pd.DataFrame(columns=["row_id", "answer"])
    previous = paths.read_json(folder / "config.json")
    if previous and previous["fingerprint"] != fingerprint:
        done = done.iloc[:0]
    paths.write_json(folder / "config.json", {"config": config, "fingerprint": fingerprint, "protocol_fingerprint": protocol.meta["fingerprint"]})
    known = dict(zip(done.row_id, done.answer))
    todo = test[~test.row_id.isin(set(known))]
    size = llm.get("batch_size", 8)
    for start in range(0, len(todo), size):
        part = todo.iloc[start:start + size]
        replies = generate_fitting(backend, [build_prompt(codes[c], protocol.classes, names, examples) for c in part.code_id])
        known.update(zip(part.row_id, replies))
        pd.DataFrame({"row_id": list(known), "answer": list(known.values())}).to_csv(answers_path, index=False)

    predicted = [parse_answer(str(known[r]), protocol.classes) for r in test.row_id]
    number = {c: i for i, c in enumerate(protocol.classes)}
    pd.DataFrame({"row_id": test.row_id, "predicted_id": [number.get(p, -1) for p in predicted], "predicted": predicted}).to_csv(folder / "predicted.csv", index=False)
    results = {"full_validation_checkpoint": metrics.evaluate_sets(protocol, test, predicted, metrics.parent_mapping()), "unparsed_share": float(np.mean([p == "unparsed" for p in predicted]))}
    paths.write_json(folder / "metrics.json", results)
    finish(folder, runs.full_config(config), fingerprint, protocol, {"examples": len(examples), "test_functions": len(test)}, {"total_seconds": round(time.time() - started, 1)}, {"backend": llm["name"]})
