"""Opt-in daily pronunciation inbox, independent of the interactive practice loop."""
from __future__ import annotations

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import time

MAX_CLIP_BYTES = 4 * 1024 * 1024
MAX_PENDING = 30
AUDIO_SUFFIXES = {'.aac', '.flac', '.m4a', '.mp3', '.mp4', '.ogg', '.oga', '.opus', '.wav', '.webm'}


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
        note = {'heard': heard, 'words': words, 'language': language, 'accent': accent,
                'suffix': path.suffix.lower()}
        with closing(self._open()) as db, db:
            db.execute('BEGIN IMMEDIATE')
            if db.execute('SELECT count(*) FROM clips WHERE audio IS NOT NULL').fetchone()[0] >= MAX_PENDING:
                return False
            cursor = db.execute('INSERT OR IGNORE INTO clips VALUES (?, ?, ?, ?)',
                                (utterance['id'], payload, json.dumps(note, ensure_ascii=False), time.time()))
            return cursor.rowcount == 1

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
                ids = db.execute('SELECT id FROM clips WHERE audio IS NOT NULL ORDER BY queued').fetchall()
                return self._batch(db, ids, analyzer, feedback)

    @staticmethod
    def _batch(db, ids, analyzer, feedback):
        done = []
        with tempfile.TemporaryDirectory(prefix='saywhat-daily-') as tmp:
            for (key,) in ids:
                audio, raw = db.execute('SELECT audio, note FROM clips WHERE id=?', (key,)).fetchone()
                note = json.loads(raw)
                path = Path(tmp) / ('recording' + note['suffix'])
                path.write_bytes(audio)
                result = analyzer.analyze_file(str(path), note['heard'], note['words'],
                                               language=note['language'], accent=note['accent'])
                score = result.get('phoneme_accuracy')
                if result.get('errors') or not isinstance(score, (int, float)) or not 0 <= score <= 100 or not result.get('words'):
                    continue
                focus = list(dict.fromkeys(w['word'] for w in result['words']
                                          if any(i.get('confidence') != 'low' for i in w.get('issues', []))))
                done.append((key, {'heard': note['heard'], 'score': score, 'tips': feedback(result), 'focus': focus}))
        if ids and not done:
            raise RuntimeError('No recordings produced a phoneme score; recordings are still queued.')
        report = [result for _, result in done]
        if report:
            with db:
                db.executemany("UPDATE clips SET audio=NULL, note='' WHERE id=?", [(key,) for key, _ in done])
                db.execute('INSERT OR REPLACE INTO latest VALUES (1, ?)', (json.dumps(report, ensure_ascii=False),))
                db.execute('DELETE FROM clips WHERE audio IS NULL AND queued < ?', (time.time() - 7 * 86400,))
        return report


def format_report(report, *, heading='SayWhat daily pronunciation'):
    sections = []
    for note in report:
        lines = [f'I heard: {note["heard"]}']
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
            lines.append('- From your recording: ' + note['heard'])
            lines.extend('  ' + tip for tip in note['tips'])
    if len(lines) == 1:
        lines.append('No specific practice targets were flagged.')
    return '\n'.join(lines)


def main():
    from .pronunciation import PronunciationAnalyzer

    parser = argparse.ArgumentParser(description='Score the SayWhat inbox and print a daily report (empty if no new clips).')
    parser.add_argument('queue', help='Same absolute SQLite path configured in the SayWhat plugin')
    parser.add_argument('--latest', action='store_true', help='Reprint the previous batch without processing or changing the inbox')
    args = parser.parse_args()
    queue = DailyQueue(args.queue)
    report = format_report(queue.latest() if args.latest else queue.process(PronunciationAnalyzer()))
    if report:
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
