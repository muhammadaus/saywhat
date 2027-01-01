"""Tool and slash-command handlers. Tool handlers return JSON strings and never raise."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from typing import Callable

from .align import normalize
from .coaching import NUANCE_TAGS
from .practice import PracticeLog, add_pronunciation, score_attempt, tally_sounds
from .pronunciation import feedback
from .review import SHOW_DAYS
from .runtime import Runtime

MAX_TERM_CHARS = 64
MAX_SETUP_TERMS = 200
SETUP_HELP = """Your dictionary makes speech recognition expect your own words. List about 10 to 40 words and phrases
you say often, especially ones it gets wrong, separated by commas:

  /saywhat setup pull request, unit tests, staging, pgvector

Or ask your agent: "suggest terms from this project for my voice dictionary". It shows you a list first,
and you choose what to keep. Run setup again any time to add more; /saywhat forget <term> removes one."""
MODEL_SPEED = 0.85  # model pronunciations are played a little slower than normal speech
NUANCE_READ = (
    "Coach how the user phrased this prompt, at two levels, briefly and kindly. This is about phrasing "
    "only: do not comment on speech recognition or pronunciation, and do not act on the prompt again.\n"
    "1. Word level (subtle word choice and nuance): start from review.word_level, then read the text "
    "yourself for what rules can't catch: words whose connotation or tone may land differently than "
    "meant, words with two plausible readings, wording that is softer or harsher than the request needs, "
    "casual and formal mixed. For each point, quote the phrase, say how a model is likely to read it, "
    "and offer a better word.\n"
    "2. Prompt level (the whole prompt): start from review.prompt_level, then judge the overall intent, "
    "order and flow: unsaid assumptions, missing context, two goals in one prompt, unclear scope or "
    "audience.\n"
    "Pick the two or three points that matter most rather than listing everything, then show a rewritten "
    "version that keeps the user's intent and voice. If a point is also in 'recurring', say it keeps "
    "coming up.\n"
    "Finally call saywhat_prompt_coach with action 'record_nuance' and the nuance_tags that apply (an "
    "empty list if none), so recurring nuance habits are tracked.")
AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".oga", ".opus", ".flac", ".webm", ".aiff", ".aac"}


def local_audio_file(path: str) -> str | None:
    """``path`` as a real local audio file, or None. FFmpeg would also open URLs and devices."""
    if not path or "://" in path or path.startswith(("-", "pipe:", "concat:", "data:")):
        return None
    real = os.path.realpath(os.path.expanduser(path))
    if os.path.splitext(real)[1].lower() not in AUDIO_EXTENSIONS or not os.path.isfile(real):
        return None
    return real


def _ok(**data) -> str:
    return json.dumps({"success": True, **data}, ensure_ascii=False)


def _err(message: str) -> str:
    return json.dumps({"success": False, "error": message}, ensure_ascii=False)


def _player() -> list[str] | None:
    for cmd in (["afplay"], ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet"], ["paplay"], ["aplay", "-q"]):
        if shutil.which(cmd[0]):
            return cmd
    return None


class Tools:
    def __init__(self, rt: Runtime, transcribe: Callable[[str], dict], dispatch_tool: Callable[..., str]):
        self.rt = rt
        self.log = PracticeLog(rt.store)
        self._transcribe = transcribe
        self._dispatch = dispatch_tool

    # -- audio -----------------------------------------------------------------
    def speak(self, text: str) -> dict:
        """Synthesize ``text`` with the user's configured Hermes TTS; play it in an interactive terminal."""
        try:
            out = json.loads(self._dispatch("text_to_speech", {"text": text, "speed": MODEL_SPEED}))
        except Exception as exc:
            return {"error": f"text_to_speech failed: {exc}"}
        if not out.get("success"):
            return {"error": out.get("error") or "text_to_speech failed"}
        path, played = out.get("file_path"), False
        player = _player()
        if path and player and sys.stdin.isatty():  # never play on a headless gateway host
            subprocess.Popen(player + [path], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, start_new_session=True)
            played = True
        model = {"file": path, "media_tag": out.get("media_tag"), "played_locally": played}
        if not played and model["media_tag"]:
            # Gateways (Telegram, Discord, ...) only send audio named in the reply itself.
            model["deliver"] = (f"Put this tag on its own line in your reply so the user hears the model "
                                f"pronunciation: {model['media_tag']}")
        return model

    # -- saywhat_practice --------------------------------------------------------
    def practice(self, args: dict, **kwargs) -> str:
        try:
            action = args.get("action")
            text = (args.get("text") or "").strip()
            if action == "start":
                if not text:
                    return _err("start needs the sentence to practise in 'text'.")
                self.rt.set_practice_target(text)
                return _ok(practising=text, model=self.speak(text),
                           next="Ask the user to record themselves saying it with voice mode. "
                                "Each recording is scored automatically until practice is stopped.")
            if action == "score":
                return self._score(text or self.rt.practice_target(), args.get("audio_path"))
            if action == "review":
                return self._review()
            if action == "stop":
                target = self.rt.practice_target()
                self.rt.set_practice_target(None)
                phrases = [p for p in self.log.progress()["phrases"] if target and p["phrase"] == target]
                return _ok(stopped=target, summary=phrases[0] if phrases else None)
            return _err("action must be start, score, review or stop.")
        except Exception as exc:
            return _err(f"saywhat_practice: {exc}")

    def _score(self, target: str | None, audio_path: str | None) -> str:
        if not target:
            return _err("No practice sentence: call with action 'start' and the sentence first.")
        if audio_path:
            local = local_audio_file(audio_path)
            if local is None:
                return _err("audio_path must be an existing local audio file (" + ", ".join(sorted(AUDIO_EXTENSIONS)) + ").")
            utt = self._transcribe(local, target=target)
        else:
            utt = self.rt.last_utterance()
            if not utt or time.time() - utt["ts"] > self.rt.setting("match_window_seconds"):
                return _err("No recent voice recording to score. Ask the user to record the sentence with voice mode.")
        attempt = score_attempt(target, utt["words"], self.rt.setting("threshold"))
        pron = utt.get("pronunciation")
        add_pronunciation(attempt, pron)
        if "pronunciation_score" in attempt and not utt.get("sounds_tallied"):
            tally_sounds(self.rt.store, pron)
            self.rt.mark(utt, sounds_tallied=True)
        progress = self.log.record(attempt)
        for word in attempt["focus"]:
            if len(word) >= 3:  # everyday dictation adapts to the words this speaker finds hard
                self.rt.dictionary.add_term(word, source="practice")
        model = self.speak(", ".join(attempt["focus"]) + ". " + target) if attempt["focus"] else None
        return _ok(**attempt, **progress, model=model,
                   coach='Start with "I heard:" and quote the full `heard` transcript as recognized, '
                         "without correcting or shortening it. Keep it separate from the practice target. "
                         "Then give the score and its change, followed by the flagged words and tips. "
                         "If there is pronunciation_feedback, add the one or two sound, stress or intonation "
                         "points that matter most, in plain words (no IPA). Phone-level findings come from an "
                         "automatic phone recognizer and can be wrong, so present them as things to try, and "
                         "trust them more when the same word was also misheard or a sound keeps recurring. "
                         "Invite another recording. Respect the speaker's accent: the goal is being "
                         "understood, not sounding native.")

    def _review(self) -> str:
        """Sound, stress and intonation feedback on the latest recording, practice or dictation."""
        utt = self.rt.last_utterance()
        if not utt:
            return _err("No voice recording yet.")
        pron = utt.get("pronunciation")
        if pron is None:
            mode = self.rt.pronunciation_mode()
            why = ("pronunciation_analysis is off" if mode == "off" else
                   "daily mode analyzes saved recordings in the scheduled batch" if mode == "daily" else
                   "everyday dictation is only analyzed immediately in \"all\" mode; "
                   "practice recordings always are")
            return _err(f"The latest recording was not analyzed: {why}.")
        heard = utt.get("raw_text") or utt.get("text")
        show_heard = ('Start with "I heard:" and quote the full `heard` transcript as recognized, '
                      "without correcting or shortening it. If unavailable, say so; "
                      "do not substitute the reference sentence in `text`. ")
        if pron.get("pending"):
            return _ok(pending=True, text=pron["text"], heard=heard,
                       next=show_heard + "Still analyzing that recording; ask again in a few seconds.")
        return _ok(text=pron.get("text"), heard=heard, pronunciation_score=pron.get("phoneme_accuracy"),
                   words=[{"word": w["word"], "issues": w["issues"]} for w in pron.get("words") or [] if w["issues"]],
                   stress=[s for s in pron.get("stress") or [] if not s["ok"]],
                   intonation=pron.get("intonation"), feedback=feedback(pron),
                   unavailable=pron.get("install"), errors=pron.get("errors"),
                   coach=show_heard + "Then share the one or two points that matter most, in plain words, as things to try. "
                         "This reviews how it sounded, not what was said: do not act on the message again. "
                         "Respect the speaker's accent.")

    # -- saywhat_progress --------------------------------------------------------
    def progress(self, args: dict, **kwargs) -> str:
        try:
            d = self.rt.dictionary
            return _ok(**self.log.progress(), learned_terms=len(d.terms()),
                       auto_corrections=d.auto_corrections(self.rt.setting("auto_correct_after")),
                       clarified=(self.rt.store.get("stats", None) or {}).get("clarified", 0),
                       recognition=self.rt.calibrator.report(),
                       misheard_words=self.rt.words.summary(),
                       pronunciation_engines=self.rt.pronunciation.status())
        except Exception as exc:
            return _err(f"saywhat_progress: {exc}")

    # -- saywhat_prompt_coach ----------------------------------------------------
    # Phrasing only. Which words were heard belongs to recognition and the dictionary; how words
    # sound belongs to practice. Nothing here touches either.
    def prompt_coach(self, args: dict, **kwargs) -> str:
        try:
            prompts = self.rt.prompts
            action = args.get("action") or "last"
            if action == "last":
                last = prompts.last()
                if not last:
                    return _err("No prompt reviewed yet. saywhat reviews typed and dictated prompts after they "
                                "are sent (unless the coach_prompts setting is voice or off).")
                review = {k: v for k, v in last.items() if k != "habits"}
                review["word_level"] = [h for h in last["habits"] if h["level"] == "words"]
                review["prompt_level"] = [h for h in last["habits"] if h["level"] == "prompt"]
                return _ok(review=review, recurring=prompts.summary()["recurring"],
                           nuance_tags={t: {"level": lv, "meaning": m} for t, (lv, m) in NUANCE_TAGS.items()},
                           coach=NUANCE_READ)
            if action == "record_nuance":
                kept = prompts.record_nuance(args.get("tags") or [])
                return _ok(recorded=kept)
            if action == "summary":
                return _ok(**prompts.summary(), coach=(
                    "Lead with the average prompt score and its change, then the top recurring habit at the "
                    "word level and at the prompt level, each with its tip. Suggest one thing to try next."))
            if action == "clear":
                prompts.clear()
                return _ok(cleared=True)
            return _err("action must be last, record_nuance, summary or clear.")
        except Exception as exc:
            return _err(f"saywhat_prompt_coach: {exc}")

    # -- saywhat_dictionary ------------------------------------------------------
    def dictionary(self, args: dict, **kwargs) -> str:
        return self._dictionary(args, user_confirmed=False)

    def _dictionary(self, args: dict, user_confirmed: bool) -> str:
        """``user_confirmed`` is True only for the user's own /saywhat command. A model-made
        'teach' counts as one confirmation: the term is offered first next time and becomes
        automatic only once the user picks it, so injected text cannot silently rewrite dictation."""
        try:
            d = self.rt.dictionary
            action = args.get("action")
            term = (args.get("term") or "").strip()
            if action == "list":
                now = time.time()
                terms = sorted(d.terms().items(), key=lambda kv: -d.strength(kv[1], now))
                return _ok(terms=[{"term": t, "uses": e["count"], "heard": e.get("seen", 0), "source": e["source"],
                                   "last_used_days_ago": round((now - e.get("last", e.get("added", now))) / 86400)}
                                  for t, e in terms],
                           mishearings=d.corrections(),
                           automatic=d.auto_corrections(self.rt.setting("auto_correct_after")),
                           never_automatic=d.rejected())
            if action == "add" and args.get("terms"):
                terms = args["terms"]
                if not isinstance(terms, list) or len(terms) > MAX_SETUP_TERMS:
                    return _err(f"terms must be a list of at most {MAX_SETUP_TERMS} words or phrases.")
                good = [t for t in terms if isinstance(t, str) and 0 < len(t.strip()) <= MAX_TERM_CHARS]
                new = d.add_terms(good)
                return _ok(new=new, already_known=len(good) - len(new), skipped=len(terms) - len(good))
            if not term or len(term) > MAX_TERM_CHARS:
                return _err(f"'{action}' needs a term of 1-{MAX_TERM_CHARS} characters.")
            if action == "add":
                return _ok(added=term, new=d.add_term(term))
            if action == "remove":
                return _ok(removed=term, existed=d.remove_term(term))
            if action == "reject":
                heard = (args.get("heard_as") or "").strip()
                if not heard or len(heard) > MAX_TERM_CHARS:
                    return _err("reject needs heard_as: the words that were heard and wrongly corrected.")
                # Safe for the model to call: it only makes saywhat ask instead of correcting.
                d.reject(heard, term)
                last = self.rt.last_utterance() or {}
                hit = next((a for a in last.get("auto", []) if a.get("inferred")
                            and a["heard"].lower() == heard.lower() and a["chosen"].lower() == term.lower()), None)
                if hit:
                    self.rt.calibrator.record_rejected(hit["prior"])
                    self.rt.words.confirm(last["id"], {normalize(hit["heard"]): hit["heard"]})
                return _ok(rejected={heard: term}, note="saywhat will ask instead of correcting this from now on.")
            if action == "teach":
                heard = (args.get("heard_as") or "").strip()
                if not heard or len(heard) > MAX_TERM_CHARS:
                    return _err("teach needs heard_as: what recognition produces instead of the term.")
                full = self.rt.setting("auto_correct_after")
                if user_confirmed:
                    d.record_correction(heard, term, weight=full)
                else:
                    d.suggest_correction(heard, term)
                return _ok(taught={heard: term}, note=(
                    "Applied automatically from the next recording." if user_confirmed else
                    f"Offered first from now on; automatic after the user confirms it {full - 1} more time(s)."))
            return _err("action must be list, add, remove, teach or reject.")
        except Exception as exc:
            return _err(f"saywhat_dictionary: {exc}")

    # -- /saywhat ------------------------------------------------------------------
    def command(self, raw_args: str = "") -> str:
        words = (raw_args or "").strip()
        verb, _, rest = words.partition(" ")
        if verb == "practice":
            rest = rest.strip()
            if not rest and self.rt.pronunciation_mode() == "daily":
                from .daily import format_practice
                queue = self.rt.daily_queue()
                return format_practice(queue.latest()) if queue else "Set daily_queue_path to use saved daily results."
            if rest in ("", "stop"):
                return self._summary(json.loads(self.practice({"action": "stop"})))
            json.loads(self.practice({"action": "start", "text": rest}))
            return f'Practising: "{rest}"\nRecord yourself with voice mode; each recording is scored. /saywhat practice stop to end.'
        if verb == "coach":
            sub = rest.strip()
            if sub == "daily":
                return (
                    "Daily reports are optional and include prompt quality by default. "
                    "/saywhat coach reviews saved feedback; "
                    "/saywhat practice shows what to work on. Neither command starts a batch.\n\n"
                    "Would you like to keep batching off, save dated reports locally, or also send them "
                    "to a private Telegram chat or a private Discord destination? "
                    "Should the report also include pronunciation (which saves voice clips for scoring)?\n"
                    "Ask your Hermes agent to set it up. Confirm the profile, time and time zone, and "
                    "the exact destination before creating a schedule or sending any transcripts. "
                    "Nothing was changed by this command."
                )
            prompt = self._coach_text(sub)
            if sub == "clear":
                return prompt
            pronunciation = self._coach_pronunciation()
            return f"Prompt quality\n{prompt}\n\n{pronunciation}" if pronunciation else prompt
        if verb == "review":
            return self._review_words(rest.strip())
        if verb == "setup":
            terms = [t.strip() for t in rest.replace("\n", ",").split(",") if t.strip()]
            if not terms:
                return SETUP_HELP
            out = json.loads(self._dictionary({"action": "add", "terms": terms}, user_confirmed=True))
            if not out["success"]:
                return out["error"]
            note = f' Skipped {out["skipped"]} that were too long.' if out["skipped"] else ""
            return (f'Added {len(out["new"])} to your dictionary' + (f': {", ".join(out["new"])}.' if out["new"] else ".")
                    + note + f" It now has {len(self.rt.dictionary.terms())} terms.")
        if verb == "teach" and "=" in rest:
            heard, term = (part.strip() for part in rest.split("=", 1))
            out = json.loads(self._dictionary({"action": "teach", "term": term, "heard_as": heard}, user_confirmed=True))
            return f'Taught: "{heard}" -> "{term}"' if out["success"] else out["error"]
        if verb == "forget" and rest.strip():
            out = json.loads(self.dictionary({"action": "remove", "term": rest.strip()}))
            return f'Forgot "{rest.strip()}"' if out.get("existed") else f'"{rest.strip()}" was not in your dictionary'
        return self._status()

    def _review_words(self, rest: str) -> str:
        """Typed by the user, so it may teach the dictionary."""
        words = self.rt.words
        if rest == "clear":
            words.clear()
            return "Cleared the words kept for review. Your dictionary is unchanged."
        if not rest:
            return words.text()
        match = re.fullmatch(r"(\d+)\s*(?:=\s*(.+)|(ok))", rest, re.IGNORECASE)
        if not match or len(match[2] or "") > MAX_TERM_CHARS:
            return "Use /saywhat review, /saywhat review 1 = <what you said>, /saywhat review 1 ok, or /saywhat review clear."
        entry = words.answer(int(match[1]), match[2])
        if entry is None:
            return "That number is not in the list. Run /saywhat review to see it again."
        if entry["status"] == "right":
            if entry["how"] == "fixed":
                self.rt.dictionary.reject(entry["heard"], entry["maybe"])
            return f'Noted: "{entry["heard"]}" was right.'
        self.rt.dictionary.record_correction(entry["heard"], entry["meant"])
        return f'Noted: you said "{entry["meant"]}", not "{entry["heard"]}". saywhat will offer it next time.'

    def _coach_pronunciation(self) -> str:
        """Display saved feedback only; a coach request never analyzes or records audio."""
        from .daily import format_report

        mode = self.rt.pronunciation_mode()
        if mode == "off":
            return ""
        if mode == "daily":
            queue = self.rt.daily_queue()
            return format_report(queue.latest(), heading="Pronunciation (latest local batch)") if queue else ""
        utterance = self.rt.last_utterance() or {}
        analyzed = utterance.get("pronunciation") or {}
        heard = utterance.get("raw_text") or utterance.get("text")
        if not heard or not analyzed or analyzed.get("pending"):
            return ""
        score = analyzed.get("phoneme_accuracy")
        tips = feedback(analyzed)
        if score is None and not tips:
            return ""
        return format_report([{"heard": heard, "score": score, "tips": tips}],
                             heading="Pronunciation (latest voice note)", confirmed_only=False)

    def _coach_text(self, sub: str) -> str:
        prompts = self.rt.prompts
        if sub == "clear":
            prompts.clear()
            return "Cleared your prompt coaching history."
        summary = prompts.summary()
        last = prompts.last()
        if not last:
            return ("No prompt reviewed yet. Type or dictate a prompt as usual; saywhat reviews its phrasing "
                    "after it is sent. (Check the saywhat coach_prompts setting if it is voice or off.)")
        lines = []
        if sub != "summary":
            excerpt = last["text"] if len(last["text"]) <= 160 else last["text"][:157] + "..."
            lines += [f'Last prompt ({last["source"]}, {last["words"]} words): "{excerpt}"',
                      f'  prompt score {last["score"]}/100']
            for level, title in (("words", "Word level"), ("prompt", "Whole prompt")):
                found = [h for h in last["habits"] if h["level"] == level]
                found_nuance = [n for n in last.get("nuance", []) if n["level"] == level]
                if not (found or found_nuance):
                    continue
                lines.append(f"  {title}:")
                for h in found:
                    ev = "; ".join(str(e) for e in h["evidence"])
                    lines.append(f'  - {h["label"]}' + (f" ({ev})" if ev else ""))
                    lines.append(f'      {h["tip"]}')
                for n in found_nuance:
                    lines.append(f'  - {n["label"]} (from the agent\'s nuance read)')
            for st in last["strengths"]:
                lines.append(f"  + {st}")
            lines.append("  For the nuance read (tone, connotation, a rewrite), ask the agent: "
                         "\"how could I have phrased that better?\"")
        if summary["prompts_reviewed"]:
            change = summary.get("change")
            mix = ", ".join(f"{n} {src}" for src, n in summary.get("sources", {}).items())
            lines.append(f'Across {summary["prompts_reviewed"]} prompts ({mix}): average prompt score '
                         f'{summary["average"]}/100' + (f" ({change:+d} lately)" if change else ""))
            for r in summary["recurring"][:4]:
                where = "word level" if r["level"] == "words" else "whole prompt"
                lines.append(f'  recurring ({where}): {r["label"]} in {r["in_prompts"]} of {r["of"]}')
        lines.append("  /saywhat coach | coach summary | coach daily | coach clear")
        return "\n".join(lines)

    def _summary(self, out: dict) -> str:
        if not out.get("stopped"):
            return "No practice in progress."
        s = out.get("summary")
        if not s:
            return f'Stopped practising "{out["stopped"]}" (no attempts scored).'
        return (f'Stopped practising "{out["stopped"]}": {s["attempts"]} attempts, '
                f'{s["first"]} -> {s["latest"]} (best {s["best"]}).')

    def _status(self) -> str:
        d = self.rt.dictionary
        auto = d.auto_corrections(self.rt.setting("auto_correct_after"))
        prog = self.log.progress()
        cal = self.rt.calibrator.report()
        lines = ["saywhat: voice input that asks instead of guessing",
                 f"  personal terms: {len(d.terms())}   automatic fixes: {len(auto)}   "
                 f"clarified so far: {(self.rt.store.get('stats', None) or {}).get('clarified', 0)}"]
        if d.needs_setup():
            lines.append("  make your own dictionary: /saywhat setup <words and phrases you say often, separated by commas>")
        if cal["answers"] or cal["auto_inferred"]:
            right = f"{round(cal['best_guess_right'] * 100)}%" if cal["best_guess_right"] is not None else "n/a"
            lines.append(f"  best guess right: {right} of answers   corrected without asking: "
                         f"{cal['auto_inferred']} ({cal['auto_rejected']} undone)")
        for heard, chosen in list(auto.items())[:5]:
            lines.append(f'    "{heard}" -> "{chosen}"')
        target = self.rt.practice_target()
        if target:
            lines.append(f'  practising: "{target}"')
        if prog["trouble_words"]:
            lines.append("  hardest words: " + ", ".join(t["word"] for t in prog["trouble_words"][:8]))
        if prog["trouble_sounds"]:
            lines.append("  sounds to work on: " + "; ".join(
                f'{s["sound"]} ({s["times"]}x, e.g. {s["in_words"][0]})' for s in prog["trouble_sounds"][:4]))
        engines = self.rt.pronunciation.status()
        lines.append(f"  pronunciation analysis: {self.rt.pronunciation_mode()}, "
                     + ("phones + stress + intonation" if engines["phonemes"] else
                        "intonation only (missing: " + ", ".join(
                            k for k in ("allosaurus", "espeak") if not engines["installed"][k]) + ")"))
        waiting = len(self.rt.words.unconfirmed(SHOW_DAYS))
        if waiting:
            lines.append(f"  doubtful words to look back on: {waiting}   see them with /saywhat review")
        last = self.rt.last_utterance()
        if last:
            flagged = ", ".join(f'"{sp["heard"]}"' for sp in last["spans"]) or "none"
            lines.append(f"  last recording flagged: {flagged}")
        coaching = self.rt.prompts.summary()
        if coaching["prompts_reviewed"]:
            top = ", ".join(r["label"].lower() for r in coaching["recurring"][:3]) or "none"
            lines.append(f'  prompt coaching: {coaching["prompts_reviewed"]} prompts reviewed, average prompt '
                         f'score {coaching["average"]}/100, recurring: {top}')
        lines.append("  /saywhat setup <terms> | practice <sentence> | practice stop | coach | review | teach <heard> = <term> | forget <term>")
        lines.append("  enable with: hermes config set stt.provider saywhat")
        return "\n".join(lines)
