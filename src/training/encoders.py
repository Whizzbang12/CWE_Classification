"""Encoders with pinned revisions, and the token cache that all runs share."""

import os

import numpy as np

from . import paths

# Revisions are pinned so that every machine downloads the same files.
ENCODERS = {
    "codebert": {"name": "microsoft/codebert-base", "revision": "3b0952feddeffad0063f274080e3c23d75e7eb39"},
    "unixcoder": {"name": "microsoft/unixcoder-base", "revision": "5604afdc964f6c53782a6813140ade5216b99006"},
}


def encoder_spec(key):
    """A known key, or a dictionary {'name': ..., 'revision': ...} (a local folder also works)."""
    return dict(ENCODERS[key]) if isinstance(key, str) else dict(key)


def load_tokenizer(spec):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(spec["name"], revision=spec.get("revision"))


def load_model(spec, num_labels):
    from transformers import AutoModelForSequenceClassification

    return AutoModelForSequenceClassification.from_pretrained(spec["name"], revision=spec.get("revision"), num_labels=num_labels)


def clean_lines(code):
    """Preprocessing of the MoEVD router: trim each line and remove empty lines."""
    return "\n".join(line.strip() for line in code.split("\n") if line.strip())


class TokenCache:
    """Token ids of each code, saved once per tokenizer, sequence length and preprocessing.

    Files are named by a fingerprint of those settings, so ids made with other settings are never read. Each writer adds its own file, so parallel runs do not disturb each other.
    """

    def __init__(self, spec, max_length=512, preprocessing="none", folder=None):
        self.spec, self.max_length, self.preprocessing = spec, max_length, preprocessing
        self.tokenizer = load_tokenizer(spec)
        vocabulary = sorted(self.tokenizer.get_vocab().items())
        self.settings = {"name": spec["name"], "revision": spec.get("revision"), "max_length": max_length, "preprocessing": preprocessing, "vocabulary": paths.fingerprint(vocabulary)}
        self.key = paths.fingerprint(self.settings)
        self.folder = (folder or paths.cache_dir()) / "tokens" / self.key
        self.ids = {}
        self._read()

    def _read(self):
        for path in sorted(self.folder.glob("*.npz")):
            with np.load(path, allow_pickle=False) as part:
                offsets, values = part["offsets"], part["values"]
                for i, code_id in enumerate(part["code_ids"]):
                    self.ids.setdefault(str(code_id), values[offsets[i]:offsets[i + 1]])

    def missing(self, code_ids):
        return [c for c in dict.fromkeys(code_ids) if c not in self.ids]

    def add(self, codes):
        """`codes` is a dictionary code_id -> source text."""
        keys = self.missing(codes)
        if not keys:
            return 0
        texts = [codes[k] for k in keys]
        if self.preprocessing == "clean_lines":
            texts = [clean_lines(t) for t in texts]
        encoded = self.tokenizer(texts, truncation=True, max_length=self.max_length)["input_ids"]
        arrays = [np.asarray(ids, dtype=np.int32) for ids in encoded]
        offsets = np.concatenate([[0], np.cumsum([len(a) for a in arrays])]).astype(np.int64)
        self.folder.mkdir(parents=True, exist_ok=True)
        paths.write_json(self.folder / "settings.json", self.settings)
        name = paths.fingerprint(keys)
        temporary = self.folder / f".{name}.{os.getpid()}.tmp"
        with open(temporary, "wb") as handle:
            np.savez_compressed(handle, code_ids=np.array(keys), offsets=offsets, values=np.concatenate(arrays))
        paths.replace(temporary, self.folder / f"{name}.npz")
        self.ids.update(zip(keys, arrays))
        return len(keys)


class TokenDataset:
    """Items for the Trainer, made from cached token ids. Order is the order of `code_ids`."""

    def __init__(self, cache, code_ids, label_ids=None):
        absent = [c for c in code_ids if c not in cache.ids]
        if absent:
            raise KeyError(f"{len(absent)} functions are not in the token cache. Run src/data_preparation/prepare_data.py first.")
        self.rows = [cache.ids[c] for c in code_ids]
        self.label_ids = None if label_ids is None else [int(x) for x in label_ids]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        item = {"input_ids": self.rows[i].tolist(), "attention_mask": [1] * len(self.rows[i])}
        if self.label_ids is not None:
            item["labels"] = self.label_ids[i]
        return item
