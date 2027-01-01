"""The ``saywhat`` speech-to-text provider: local faster-whisper with word confidence."""

from __future__ import annotations

import importlib.util
import logging
import os
import sys
import threading
from typing import Any, Optional

from agent.transcription_provider import TranscriptionProvider

from . import recap
from .align import normalize
from .confidence import analyze, drop_recited_hint, hotword_terms, settle_by_context, words_from_segments
from .dictionary import HINT_TERMS, hint_terms, recognizer_hint
from .runtime import Runtime

NAME = "saywhat"
MODELS = ("tiny", "base", "small", "medium", "large-v3", "distil-large-v3", "turbo")


def is_faster_whisper_model(name: Optional[str]) -> bool:
    """True for a faster-whisper size name, a Hugging Face repo id or a local model directory.
    Callers may forward another engine's model id (e.g. OpenAI's "whisper-1"); that is not ours."""
    if not name:
        return False
    if "/" in name or os.path.isdir(name):
        return True
    from faster_whisper import available_models
    return name in available_models()


class Words(list):
    language = ""  # what Whisper took the recording for


class Recognizer:
    """faster-whisper models, loaded once per (model, device) and shared across threads."""

    def __init__(self):
        self._models: dict[tuple[str, str], Any] = {}
        self._lock = threading.Lock()

    def _model(self, name: str, device: str):
        key = (name, device)
        with self._lock:
            if key not in self._models:
                from faster_whisper import WhisperModel
                compute = "int8" if device in ("auto", "cpu") else "default"
                self._models[key] = WhisperModel(name, device=device, compute_type=compute)
            return self._models[key]

    def words(self, file_path: str, *, model: str, device: str, language: Optional[str],
              prompt: Optional[str], hotwords: Optional[str]) -> list[dict]:
        whisper = self._model(model, device)
        segments, info = whisper.transcribe(
            file_path, language=language or None, initial_prompt=prompt or None,
            hotwords=hotwords or None, word_timestamps=True, beam_size=5,
            condition_on_previous_text=False)
        words = Words(words_from_segments(list(segments)))
        words.language = info.language
        return words


def transcribe_utterance(runtime: Runtime, recognizer: Recognizer, file_path: str, *,
                         model: Optional[str] = None, language: Optional[str] = None,
                         prompt: Optional[str] = None, source: str = "", target: Optional[str] = None) -> dict:
    """Recognize ``file_path``, re-listen around uncertain words, and return the utterance.
    ``target`` is the sentence the user meant to say (practice); its pronunciation is analyzed
    before returning. Without one, the pronunciation_analysis setting "all" analyzes dictation
    against the transcript in the background."""
    model = model if is_faster_whisper_model(model) else runtime.setting("whisper_model")
    language = language or runtime.setting("language") or None
    device = runtime.setting("device")
    # While practising, listen like a stranger would: no personal vocabulary, no learned fixes,
    # so the score reflects how clearly the user is understood, not how well saywhat knows them.
    practising = bool(runtime.practice_target())
    personal = [] if practising else runtime.dictionary.prompt_terms(HINT_TERMS)
    hint = recognizer_hint(personal)
    if hint and prompt:  # saywhat's own pre_transcription hook adds the same sentence; twice only costs time
        prompt = prompt.replace(hint, "").strip() or None
    words = recognizer.words(file_path, model=model, device=device, language=language,
                             prompt=None if practising else prompt, hotwords=hint)
    spoken = language or getattr(words, "language", "") or ""
    words = drop_recited_hint(words, hint_terms(personal))
    d = runtime.dictionary

    infer = runtime.setting("auto_correct_confidence")

    def build(alt_text=None):
        return analyze(words, vocabulary=d.vocabulary(), corrections=d.corrections(),
                       auto={} if practising else d.auto_corrections(runtime.setting("auto_correct_after")),
                       threshold=runtime.setting("threshold"),
                       max_candidates=runtime.setting("max_candidates"),
                       alt_text=alt_text, source=source, personal=() if practising else personal,
                       unfamiliar_below=0.0 if practising else runtime.setting("ask_unfamiliar_below"),
                       known=() if practising else tuple(d.terms()),
                       infer_above=None if practising or infer >= 1.0 else infer,  # 1.0 turns it off
                       calibrator=runtime.calibrator, rejected=d.rejected())

    utterance = build()
    if utterance["spans"] and not practising:
        # Second listen, biased toward the terms the first pass might have meant.
        bias = hotword_terms(utterance) + [t for t in personal if t not in hotword_terms(utterance)]
        alt_words = recognizer.words(file_path, model=model, device=device, language=language,
                                     prompt=", ".join(bias), hotwords=" ".join(bias))
        alt_text = " ".join(w["w"] for w in alt_words)
        if normalize(alt_text) != normalize(utterance["raw_text"]):
            utterance = build(alt_text)
    if not practising and runtime.asks_by_context() and (language or "en").lower().startswith("en"):
        settle_by_context(utterance, runtime.sentences, own=d.terms())
    if not practising:
        d.touch(utterance["text"])
        if any(a.get("inferred") for a in utterance["auto"]):
            runtime.calibrator.record_inferred(sum(1 for a in utterance["auto"] if a.get("inferred")))
        try:
            runtime.words.log(utterance, runtime.source)
        except Exception:  # a review must never cost the user their dictation
            logging.getLogger(__name__).warning("saywhat could not keep the doubtful words for review", exc_info=True)
    _pronunciation(runtime, utterance, file_path, words, target or runtime.practice_target(), spoken)
    runtime.remember(utterance)
    return utterance


def _pronunciation(runtime: Runtime, utterance: dict, file_path: str, words: list[dict],
                   target: Optional[str], spoken: str = "") -> None:
    mode = runtime.pronunciation_mode()
    store = runtime.coaching_store
    queue = runtime.daily_queue() if mode == "daily" else None
    dictated = not target and bool((utterance.get("raw_text") or "").strip()) and not utterance.get("garbled")
    if dictated:
        try:
            recap.note_status(store, mode=mode, queue=str(queue.path) if queue else "", python=sys.executable,
                              accent=runtime.setting("reference_accent"),
                              other_language="" if recap.english(spoken) else spoken)
        except Exception:
            logging.getLogger(__name__).debug("saywhat could not note the recap's settings", exc_info=True)
    if mode == "off":
        return
    kw = {"language": runtime.setting("language"), "accent": runtime.setting("reference_accent")}
    if mode == "daily":
        if dictated and recap.english(spoken):
            try:
                if not queue or not queue.save(file_path, utterance, **kw):
                    logging.getLogger(__name__).debug("SayWhat daily inbox did not accept a recording")
            except Exception:
                # Dictation should continue if the queue is unavailable. Avoid logging private input.
                logging.getLogger(__name__).warning("SayWhat daily inbox could not save a recording")
        return
    analyzer = runtime.pronunciation
    if target:
        utterance["pronunciation"] = analyzer.analyze_file(file_path, target, words, **kw)
    elif mode == "all" and utterance["text"].strip() and not utterance.get("garbled"):
        utterance["pronunciation"] = {"text": utterance["text"], "pending": True}
        analyzer.analyze_later(file_path, utterance["text"], words,
                               lambda result: runtime.record_pronunciation(utterance, result), **kw)
        if dictated and recap.english(spoken):
            try:
                runtime.collect_for_recap(file_path, recap.describe(utterance, **kw))
            except Exception:  # a recap must never cost the user their dictation
                logging.getLogger(__name__).warning("saywhat could not add a recording to the recap", exc_info=True)


class SaywhatTranscriptionProvider(TranscriptionProvider):
    def __init__(self, runtime: Runtime, recognizer: Recognizer | None = None):
        self._runtime = runtime
        self._recognizer = recognizer or Recognizer()

    @property
    def name(self) -> str:
        return NAME

    @property
    def display_name(self) -> str:
        return "saywhat (local, asks when unsure)"

    def is_available(self) -> bool:
        return importlib.util.find_spec("faster_whisper") is not None

    def list_models(self) -> list[dict[str, Any]]:
        return [{"id": m, "display": m} for m in MODELS]

    def default_model(self) -> Optional[str]:
        return self._runtime.setting("whisper_model")

    def transcribe(self, file_path: str, *, model: Optional[str] = None,
                   language: Optional[str] = None, **extra: Any) -> dict[str, Any]:
        try:
            utterance = transcribe_utterance(
                self._runtime, self._recognizer, file_path, model=model, language=language,
                prompt=extra.get("prompt"), source=str(extra.get("source") or ""))
            return {"success": True, "transcript": utterance["text"], "provider": NAME}
        except Exception as exc:  # the provider contract forbids raising
            return {"success": False, "transcript": "", "provider": NAME, "error": f"saywhat: {exc}"}
