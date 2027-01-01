"""The daily report, and the inbox of recordings it can check."""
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
MAX_PENDING = 100
MAX_AGE = 2 * 86400  # longer than the day between two reports, so a late report still finds them
AUDIO_SUFFIXES = {'.aac', '.flac', '.m4a', '.mp3', '.mp4', '.ogg', '.oga', '.opus', '.wav', '.webm'}


class DailyQueue:
    """Recordings waiting for the daily report to check them, for a worker outside the Hermes process."""

    def __init__(self, path):
        self.path = Path(path).expanduser().resolve()

    def _open(self):
        self.path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        os.close(os.open(self.path, os.O_CREAT | os.O_WRONLY, 0o600))
        db = sqlite3.connect(self.path, timeout=10)
        db.execute('PRAGMA secure_delete=ON')
        db.execute('CREATE TABLE IF NOT EXISTS clips ('
                   'id TEXT PRIMARY KEY, audio BLOB, note TEXT NOT NULL, queued REAL NOT NULL)')
        return db

    def save(self, path, utterance, *, language, accent):
        from . import recap
        path = Path(path)
        if not utterance['words'] or path.suffix.lower() not in AUDIO_SUFFIXES:
            return False
        with path.open('rb') as audio:
            payload = audio.read(MAX_CLIP_BYTES + 1)
        if not 0 < len(payload) <= MAX_CLIP_BYTES:
            return False
        note = {**recap.describe(utterance, language=language, accent=accent), 'suffix': path.suffix.lower()}
        with closing(self._open()) as db, db:
            db.execute('BEGIN IMMEDIATE')
            db.execute('DELETE FROM clips WHERE queued < ?', (time.time() - MAX_AGE,))
            # Full: the oldest recordings make room, so today's speech is what gets checked.
            db.execute('DELETE FROM clips WHERE audio IS NOT NULL AND id NOT IN (SELECT id FROM clips '
                       'WHERE audio IS NOT NULL ORDER BY queued DESC LIMIT ?)', (MAX_PENDING - 1,))
            cursor = db.execute('INSERT OR IGNORE INTO clips VALUES (?, ?, ?, ?)',
                                (utterance['id'], payload, json.dumps(note, ensure_ascii=False), time.time()))
            return cursor.rowcount == 1

    def process(self, analyzer, store, ordinary=None):
        """Add the waiting recordings to the pronunciation recap in ``store``, deleting each one once it is
        checked. Returns how many were checked; the rest stay for the next run."""
        import fcntl
        from . import recap
        from .prosody import load_audio

        problem = recap.missing()
        if problem:
            recap.note_status(store, problem=problem)
            return 0
        self.path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        lock = self.path.with_suffix(self.path.suffix + '.lock')
        checked = 0
        with os.fdopen(os.open(lock, os.O_CREAT | os.O_RDWR, 0o600), 'r+b') as handle, \
                tempfile.TemporaryDirectory(prefix='saywhat-daily-') as tmp, closing(self._open()) as db:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return 0  # another run is already checking them
            with db:
                db.execute('DELETE FROM clips WHERE queued < ?', (time.time() - MAX_AGE,))
            for (key,) in db.execute('SELECT id FROM clips WHERE audio IS NOT NULL ORDER BY queued').fetchall():
                row = db.execute('SELECT audio, note FROM clips WHERE id=?', (key,)).fetchone()
                if row is None or row[0] is None:
                    continue  # made room for a newer one meanwhile
                note = json.loads(row[1])
                if 'words' in note:  # saved by an older version otherwise: nothing to check it against
                    path = Path(tmp) / ('recording' + note['suffix'])
                    path.write_bytes(row[0])
                    try:
                        samples = load_audio(str(path))
                    except Exception as exc:
                        recap.note_status(store, problem=f'A saved recording could not be read ({type(exc).__name__}).')
                        continue
                    if not recap.collect(store, analyzer, samples, note, ordinary):
                        continue
                    checked += 1
                with db:  # the id stays for a while, so the same recording is not counted twice
                    db.execute("UPDATE clips SET audio=NULL, note='' WHERE id=?", (key,))
        return checked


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
    from . import recap
    from .shared_state import SharedCoachingStore

    parser = argparse.ArgumentParser(description='Report on today\'s dictation, pronunciation and prompts.')
    parser.add_argument('queue', nargs='?', help='The inbox of saved recordings (default: the one the plugin is set to use)')
    parser.add_argument('--coaching-store', help='Override the usual local shared coaching history path')
    parser.add_argument('--report-dir', help='Save the report as a private dated text file in this directory')
    parser.add_argument('--latest', action='store_true', help='Show the pronunciation recap without checking new recordings')
    args = parser.parse_args()
    now = time.time()
    store = SharedCoachingStore(args.coaching_store)
    known = recap.status(store)
    inbox = args.queue or (known.get('queue') if known.get('mode') == 'daily' else None)
    if inbox and not args.latest:
        from .context import SentenceModel
        from .pronunciation import PronunciationAnalyzer
        DailyQueue(inbox).process(PronunciationAnalyzer(), store, SentenceModel().voucher())
    pronunciation = '' if known.get('mode') == 'off' else recap.text(store, now=now)
    if args.latest:
        report = pronunciation
    else:
        from .review import format_daily
        report = '\n\n'.join(filter(None, [format_daily(store, now), pronunciation, format_prompt_quality(store, now)]))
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
