"""Does a doubtful word fit the rest of the sentence?

Speech recognition rates a word by its sound, and the words before it. This asks a small language model
to fill the gap from the words on *both* sides: "Add a ___ for the case where the name is empty". It runs
on this machine with onnxruntime and tokenizers, which faster-whisper already installs; no text leaves it.
"""

from __future__ import annotations

import logging
import threading

log = logging.getLogger(__name__)

MODEL = "Xenova/distilbert-base-uncased"  # English, 68 MB
REVISION = "5d73105e39e322b779ff7a8fcd11530fa579165b"
AROUND = 60  # words of context on each side


class SentenceModel:
    """Loaded on first use. Until it is downloaded, or if that fails, it has no opinion and saywhat asks
    as it would without it: a dictation never waits for the download."""

    def __init__(self):
        self._lock = threading.Lock()
        self._loaded = None  # (tokenizer, session), or False when it can't be used
        self._download = None

    def _load(self):
        with self._lock:
            if self._loaded is None and not (self._download and self._download.is_alive()):
                try:
                    self._loaded = self._open(local=True)
                except ImportError as exc:
                    self._give_up(exc)
                except Exception:  # not downloaded yet
                    self._download = threading.Thread(target=self._fetch, daemon=True)
                    self._download.start()
            return self._loaded

    def _fetch(self) -> None:
        try:
            self._loaded = self._open(local=False)
        except Exception as exc:
            self._give_up(exc)

    def _give_up(self, exc) -> None:
        log.warning("saywhat can't check words against their sentence, so it will ask more often: %s", exc)
        self._loaded = False

    @staticmethod
    def _open(local: bool):
        import onnxruntime
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer
        vocabulary, weights = (hf_hub_download(MODEL, name, revision=REVISION, local_files_only=local)
                               for name in ("tokenizer.json", "onnx/model_quantized.onnx"))
        return Tokenizer.from_file(vocabulary), onnxruntime.InferenceSession(weights, providers=["CPUExecutionProvider"])

    def ordinary(self, text: str) -> bool:
        """Every word is common enough to be a single entry in the model's vocabulary."""
        loaded = self._load()
        return bool(loaded) and all(len(loaded[0].encode(w, add_special_tokens=False).ids) == 1 for w in text.split())

    def voucher(self):
        """``ordinary`` if the model is already on this machine, else None. Never downloads it."""
        if self._loaded is None:
            try:
                self._loaded = self._open(local=True)
            except Exception:
                return None
        return self.ordinary if self._loaded else None

    def fit(self, left: list[str], text: str, right: list[str]) -> float | None:
        """Log-probability per word of ``text`` between ``left`` and ``right``; higher fits better."""
        loaded = self._load()
        if not loaded or not text.split():
            return None
        try:
            import numpy as np
            tokenizer, session = loaded

            def ids(words):
                return tokenizer.encode(" ".join(words), add_special_tokens=False).ids
            before, gap, after = ids(left[-AROUND:])[-240:], ids(text.split()), ids(right[:AROUND])[:240]
            if not gap or len(gap) > 24:
                return None
            row = np.array([[tokenizer.token_to_id("[CLS]"), *before, *[tokenizer.token_to_id("[MASK]")] * len(gap),
                             *after, tokenizer.token_to_id("[SEP]")]], dtype=np.int64)
            logits = session.run(None, {"input_ids": row, "attention_mask": np.ones_like(row)})[0][0]
            logits = logits[1 + len(before):1 + len(before) + len(gap)]
            top = logits.max(axis=1)
            total = top + np.log(np.exp(logits - top[:, None]).sum(axis=1))
            return float((logits[np.arange(len(gap)), gap] - total).sum() / len(text.split()))
        except Exception:
            log.warning("saywhat could not check a word against its sentence", exc_info=True)
            return None
