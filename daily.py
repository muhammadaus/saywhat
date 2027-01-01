"""Opt-in daily pronunciation inbox, independent of the interactive practice loop."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
from datetime import datetime
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import time

MAX_CLIP_BYTES = 4 * 1024 * 1024
MAX_PENDING = 30
MAX_AGE = 86400
AUDIO_SUFFIXES = {'.aac', '.flac', '.m4a', '.mp3', '.mp4', '.ogg', '.oga', '.opus', '.wav', '.webm'}


class NoPronunciationScore(RuntimeError):
    pass


class DailyQueue:
    def __init__(self, path):
        self.path = Path(path).expanduser().resolve()

    def _open(self):
        self.path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        os.close(os.open(self.path, os.O_CREAT | os.O_WRONLY, 0o600))
        db = sqlite3.connect(self.path, timeout=10)
        db.execute('PRAGMA secure_delete=ON')
        db.executescript('''
            CREATE TABLE IF NOT EXISTS clips (
                id TEXT PRIMARY KEY, audio BLOB, note TEXT NOT NULL, queued REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS latest (
                slot INTEGER PRIMARY KEY CHECK (slot=1), report TEXT NOT NULL
            );
        ''')
        return db

    def save(self, path, utterance, words, *, language, accent):
        path = Path(path)
        heard = utterance.get('raw_text') or utterance.get('text') or ''
        if not heard.strip() or path.suffix.lower() not in AUDIO_SUFFIXES:
            return False
        with path.open('rb') as audio:
            payload = audio.read(MAX_CLIP_BYTES + 1)
        if not 0 < len(payload) <= MAX_CLIP_BYTES:
            return False
        note = {'language': language, 'accent': accent,
                'suffix': path.suffix.lower()}
        with closing(self._open()) as db, db:
            db.execute('BEGIN IMMEDIATE')
            db.execute('DELETE FROM clips WHERE queued < ?', (time.time() - MAX_AGE,))
            if db.execute('SELECT count(*) FROM clips WHERE audio IS NOT NULL').fetchone()[0] >= MAX_PENDING:
                return False
            cursor = db.execute('INSERT OR IGNORE INTO clips VALUES (?, ?, ?, ?)',
                                (utterance['id'], payload, json.dumps(note, ensure_ascii=False), time.time()))
            return cursor.rowcount == 1

    def confirm(self, key, spans):
        """Attach user-confirmed word targets to an existing opt-in recording."""
        if not spans or not self.path.is_file():
            return
        with closing(self._open()) as db, db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute('SELECT note FROM clips WHERE id=? AND audio IS NOT NULL', (key,)).fetchone()
            if row:
                note = json.loads(row[0])
                note['confirmed'] = spans[:12]
                db.execute('UPDATE clips SET note=? WHERE id=?', (json.dumps(note), key))

    def latest(self):
        if not self.path.is_file():
            return []
        with closing(self._open()) as db:
            row = db.execute('SELECT report FROM latest WHERE slot=1').fetchone()
        return json.loads(row[0]) if row else []

    def process(self, analyzer):
        """Score the current inbox, leaving failures queued and removing successful audio."""
        import fcntl
        from .pronunciation import feedback

        self.path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        lock = self.path.with_suffix(self.path.suffix + '.lock')
        with os.fdopen(os.open(lock, os.O_CREAT | os.O_RDWR, 0o600), 'r+b') as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with closing(self._open()) as db:
                with db:
                    db.execute('DELETE FROM clips WHERE queued < ?', (time.time() - MAX_AGE,))
                ids = db.execute('SELECT id FROM clips WHERE audio IS NOT NULL ORDER BY queued').fetchall()
                return self._batch(db, ids, analyzer, feedback)

    @staticmethod
    def _batch(db, ids, analyzer, feedback):
        done = []
        attempted = False
        with tempfile.TemporaryDirectory(prefix='saywhat-daily-') as tmp:
            for (key,) in ids:
                audio, raw = db.execute('SELECT audio, note FROM clips WHERE id=?', (key,)).fetchone()
                note = json.loads(raw)
                if not note.get('confirmed'):
                    continue
                attempted = True
                path = Path(tmp) / ('recording' + note['suffix'])
                path.write_bytes(audio)
                from .prosody import load_audio, SR
                try:
                    samples = load_audio(str(path))
                except Exception:
                    continue
                for span in note['confirmed']:
                    start, end = span['start'], span['end']
                    if not 0 <= start < end <= len(samples) / SR + .02:
                        continue
                    target = span['term']
                    result = analyzer.analyze(samples[int(start * SR):int((end + .08) * SR)], target, [],
                                              language=note['language'], accent=note['accent'])
                    score = result.get('phoneme_accuracy')
                    if not isinstance(score, (int, float)) or not 0 <= score <= 100 or not result.get('words'):
                        continue
                    focus = [target] if any(i.get('confidence') in ('medium', 'high')
                                             for w in result['words'] for i in w.get('issues', [])) else []
                    done.append((key, {'heard': '', 'target': target, 'score': score,
                                       'tips': feedback(result) if focus else [], 'focus': focus}))
        if attempted and not done:
            raise NoPronunciationScore('No confirmed targets produced a phoneme score; recordings are still queued.')
        report = [result for _, result in done]
        if report:
            with db:
                db.executemany("UPDATE clips SET audio=NULL, note='' WHERE id=?", [(key,) for key, _ in done])
                db.execute('INSERT OR REPLACE INTO latest VALUES (1, ?)', (json.dumps(report, ensure_ascii=False),))
                db.execute('DELETE FROM clips WHERE audio IS NULL AND queued < ?', (time.time() - 7 * 86400,))
        return report


def format_report(report, *, heading='SayWhat daily pronunciation', confirmed_only=True):
    sections = []
    for note in report:
        if confirmed_only and (not note.get("target") or not note.get("focus")):
            continue
        lines = [f'Confirmed target: {note["target"]}' if confirmed_only else f'I heard: {note["heard"]}']
        if note['score'] is not None:
            lines.append(f'Sound match: {note["score"]}/100 (estimate vs. the analysis reference).')
        lines.extend('- ' + tip for tip in note['tips'])
        sections.append('\n'.join(lines))
    return heading + '\n\n' + '\n\n'.join(sections) if sections else ''


def format_practice(report):
    if not report:
        return 'No daily pronunciation results yet. Come back after the next batch.'
    focus = list(dict.fromkeys(word for note in report for word in note['focus']))
    lines = ['Practice from your latest daily results:']
    if focus:
        lines.append('Words to revisit: ' + ', '.join(focus))
    for note in report:
        if note['tips']:
            if not note.get('target'):
                continue
            lines.append('- Confirmed target: ' + note['target'])
            lines.extend('  ' + tip for tip in note['tips'])
    if len(lines) == 1:
        lines.append('No specific practice targets were flagged.')
    return '\n'.join(lines)


def format_prompt_quality(store, now):
    reviews = [row for row in store.get('prompt_reviews', [])
               if now - 86400 < row['ts'] <= now]
    if not reviews:
        return ''
    evidence = {'missing_context': 'State the context that would change the result.',
                'mixed_intent': 'Separate the objectives and name the primary deliverable.',
                'unclear_scope': 'Specify what is in scope and how the result will be judged.',
                'unclear_audience': 'Say who will use the result and what they need from it.',
                'implied_assumption': 'Spell out assumptions that could change the result.'}
    habits = Counter(key for row in reviews for key in set(row.get('habits', []) + row.get('nuance', [])) if key in evidence)
    if not habits:
        return ''
    key, count = habits.most_common(1)[0]
    return f'Prompt coaching (last 24 hours)\n{evidence[key]} Flagged in {count} saved review(s).'



def save_report(directory, report, now):
    directory = Path(directory).expanduser()
    directory.mkdir(parents=True, mode=0o700, exist_ok=True)
    stamp = datetime.fromtimestamp(now).astimezone().strftime('%Y-%m-%d_%H%M%S%z')
    fd, _ = tempfile.mkstemp(prefix=f'saywhat-{stamp}-', suffix='.txt', dir=directory)
    with os.fdopen(fd, 'w', encoding='utf-8') as output:
        output.write(report + '\n')


def main():
    from .shared_state import SharedCoachingStore

    parser = argparse.ArgumentParser(description='Report on daily prompt quality and optionally score queued pronunciation.')
    parser.add_argument('queue', nargs='?', help='Opt in to pronunciation: pass the SQLite path configured in the plugin')
    parser.add_argument('--coaching-store', help='Override the usual local shared coaching history path')
    parser.add_argument('--report-dir', help='Save the report as a private dated text file in this directory')
    parser.add_argument('--latest', action='store_true', help='Reprint the last pronunciation batch without scoring')
    args = parser.parse_args()
    now = time.time()
    if args.latest:
        if not args.queue:
            parser.error('--latest requires a pronunciation queue')
        report = format_report(DailyQueue(args.queue).latest())
    else:
        from .review import format_daily
        store = SharedCoachingStore(args.coaching_store)
        sections = ['\n\n'.join(filter(None, [format_daily(store, now), format_prompt_quality(store, now)]))]
        if args.queue:
            from .pronunciation import PronunciationAnalyzer
            try:
                sections.append(format_report(DailyQueue(args.queue).process(PronunciationAnalyzer())))
            except NoPronunciationScore:
                if not sections[0]:
                    raise
                sections.append('Pronunciation: no score available; recordings are still queued for retry.')
        report = '\n\n'.join(filter(None, sections))
    if report:
        if args.report_dir:
            save_report(args.report_dir, report, now)
        print(report)


if __name__ == '__main__':
    if not __package__:
        import sys
        import types
        scale_package = types.ModuleType('_saywhat_daily')
        scale_package.__path__ = [str(Path(__file__).resolve().parent)]
        sys.modules[scale_package.__name__] = scale_package
        __package__ = scale_package.__name__
    main()
