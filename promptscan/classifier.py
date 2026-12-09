"""The promptscan classifier: a fine-tuned DeBERTa-v3 that outputs P(injection).

Long inputs are scored in overlapping windows and the max window score wins, so an
injection buried in page 3 of a document is not diluted by pages 1 and 2.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any

import torch
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from .windows import encode_windows

DEFAULT_REPO = "0xdewy/promptscan"
DEFAULT_REVISION = "63137cbac3bc1b59d1115bc7c277aae69ed4d97c"


class OnnxModel:
    """ONNX Runtime session with the part of the transformers API ``score`` uses.

    Runs on CPU whatever device is requested.
    """

    def __init__(self, path: Path, config):
        import onnxruntime

        opts = onnxruntime.SessionOptions()
        opts.graph_optimization_level = (
            onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
        )
        opts.inter_op_num_threads = 1
        self.session = onnxruntime.InferenceSession(
            str(path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.inputs = {i.name for i in self.session.get_inputs()}
        self.config = config

    def to(self, device):
        return self

    def eval(self):
        return self

    def probs(self, batch, pos: int) -> list[float]:
        import numpy as np

        feed = {
            k: np.asarray(v, dtype=np.int64)
            for k, v in batch.items()
            if k in self.inputs
        }
        logits = self.session.run(["logits"], feed)[0].astype(np.float32)
        shifted = logits - logits.max(axis=-1, keepdims=True)
        exp = np.exp(shifted)
        return (exp / exp.sum(axis=-1, keepdims=True))[:, pos].tolist()


class Classifier:
    def __init__(
        self,
        model,
        tokenizer,
        threshold: float,
        max_length: int,
        device: str = "cpu",
        context_tokens: int = 0,
    ):
        self.model = model.to(device).eval()
        self.tokenizer = tokenizer
        self.threshold = threshold
        self.max_length = max_length
        self.device = device
        self.context_tokens = context_tokens
        labels = {v.lower(): k for k, v in model.config.id2label.items()}
        self.pos = labels.get("injection", 1)

    @classmethod
    def load(
        cls,
        path: str | None = None,
        device: str = "cpu",
        revision: str | None = None,
    ) -> "Classifier":
        path = path or DEFAULT_REPO
        requested = device
        if device == "auto":
            device = (
                "cuda"
                if torch.cuda.is_available()
                else "mps"
                if torch.backends.mps.is_available()
                else "cpu"
            )
        local = Path(path).is_dir()
        revision = revision or (DEFAULT_REVISION if path == DEFAULT_REPO else None)
        kwargs = {} if local else {"revision": revision}
        onnx = Path(path, "model.onnx")
        has_safetensors = local and any(Path(path).glob("*.safetensors"))
        use_onnx = (
            local
            and onnx.exists()
            and importlib.util.find_spec("onnxruntime")
            and (device == "cpu" or not has_safetensors)
        )
        if use_onnx:
            if requested not in ("auto", "cpu"):
                raise ValueError(
                    f"ONNX model in {path} supports CPU only "
                    f"(requested device {requested!r})"
                )
            config = AutoConfig.from_pretrained(path, trust_remote_code=False)
            model = OnnxModel(onnx, config)
            device = "cpu"
        else:
            model = AutoModelForSequenceClassification.from_pretrained(
                path,
                dtype=torch.float32,
                use_safetensors=True,
                trust_remote_code=False,
                **kwargs,
            )
        resolved = getattr(model.config, "_commit_hash", None) or revision
        tok = AutoTokenizer.from_pretrained(
            path,
            trust_remote_code=False,
            **({} if local else {"revision": resolved}),
        )
        meta = getattr(model.config, "promptscan", None) or {}
        classifier = cls(
            model,
            tok,
            float(meta.get("threshold", 0.5)),
            int(meta.get("max_length", 512)),
            device,
            context_tokens=int(meta.get("context_tokens", 0)),
        )
        classifier._identity = {
            "source": str(path),
            "revision": resolved if not local else None,
        }
        classifier._artifacts = Path(path) if local else None
        return classifier

    @property
    def identity(self) -> dict[str, Any]:
        """Model source and revision; a local model also gets an artifact hash.

        The hash reads every weight file, so it runs on first access only.
        """
        if self._artifacts is not None:
            digest = hashlib.sha256()
            names = {
                "config.json",
                "model.onnx",
                "model.safetensors.index.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
                "added_tokens.json",
                "vocab.txt",
                "vocab.json",
                "merges.txt",
                "spm.model",
                "tokenizer.model",
                "sentencepiece.bpe.model",
            }
            names.update(file.name for file in self._artifacts.glob("*.safetensors"))
            hashed = []
            for name in sorted(names):
                file = self._artifacts / name
                if file.exists():
                    hashed.append(name)
                    digest.update(name.encode())
                    with file.open("rb") as stream:
                        for block in iter(lambda: stream.read(1024 * 1024), b""):
                            digest.update(block)
            self._identity["artifact_sha256"] = digest.hexdigest()
            self._identity["hashed_files"] = hashed
            self._artifacts = None
        return self._identity

    @torch.inference_mode()
    def score(self, texts: list[str], batch: int = 16) -> list[float]:
        """P(injection) per text; max over overlapping windows for long texts."""
        if not texts:
            return []
        enc = encode_windows(
            self.tokenizer, texts, self.max_length, self.context_tokens
        )
        owner = enc["overflow_to_sample_mapping"]
        scores = [0.0] * len(texts)
        # Group similarly sized windows so short prompts do not get padded to
        # 512 tokens alongside long documents. Ownership still follows encoding.
        order = sorted(range(len(owner)), key=lambda i: len(enc["input_ids"][i]))
        # CPU attention is memory-bound: full windows run fastest one at a time,
        # while short prompts still share a batch. Cap tokens per CPU batch.
        is_onnx = isinstance(self.model, OnnxModel)
        cpu = self.device == "cpu" or is_onnx
        batches, indices = [], []
        for i in order:
            width = len(enc["input_ids"][i])
            if indices and (
                len(indices) == batch
                or (cpu and (len(indices) + 1) * width > self.max_length)
            ):
                batches.append(indices)
                indices = []
            indices.append(i)
        batches += [indices] if indices else []
        for indices in batches:
            fields = {
                k: [enc[k][i] for i in indices]
                for k in ("input_ids", "attention_mask")
            }
            if is_onnx:
                chunk = self.tokenizer.pad(fields, return_tensors="np")
                p = self.model.probs(chunk, self.pos)
            else:
                chunk = self.tokenizer.pad(fields, return_tensors="pt").to(self.device)
                p = torch.softmax(self.model(**chunk).logits.float(), -1)[
                    :, self.pos
                ].tolist()
            for i, pj in zip(indices, p, strict=True):
                o = owner[i]
                scores[o] = max(scores[o], pj)
        return scores

    def predict(self, text: str) -> dict[str, Any]:
        p = self.score([text])[0]
        hit = p >= self.threshold
        return {
            "prediction": "INJECTION" if hit else "SAFE",
            "confidence": p if hit else 1 - p,
            "score": p,
            "threshold": self.threshold,
        }

    def save(self, path: str, **meta) -> None:
        from .scan import SCANNER_POLICY_VERSION

        settings = {
            "threshold": self.threshold,
            "max_length": self.max_length,
            "context_tokens": self.context_tokens,
            "scanner_policy": SCANNER_POLICY_VERSION,
            **meta,
        }
        serialized = json.dumps(settings, indent=1, allow_nan=False)
        self.model.config.promptscan = settings
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        Path(path, "promptscan.json").write_text(serialized)
