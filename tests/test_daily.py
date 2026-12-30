import time

from saywhat.daily import DailyQueue, format_report
from saywhat.runtime import Runtime
from saywhat.tools import Tools


import pytest


@pytest.fixture(autouse=True)
def fake_decode(monkeypatch):
    from saywhat import prosody
    monkeypatch.setattr(prosody, 'load_audio', lambda path: [0] * prosody.SR)


class Analyzer:
    def analyze(self, samples, text, words, **kwargs):
        assert samples and text == 'think'
        return {'phoneme_accuracy': 85, 'words': [{'word': 'think', 'issues': [
            {'kind': 'dropped', 'say': 'th', 'confidence': 'high', 'tip': 'Try the th sound'}]}]}


def test_save_silently_then_batch_and_practice_from_previous_results(tmp_path, store):
    queue = DailyQueue(tmp_path / 'queue.sqlite3')
    rt = Runtime(store, lambda key, default: 'daily' if key == 'pronunciation_analysis' else default, daily_queue=queue)
    rt.pronunciation = Analyzer()
    from saywhat.provider import _pronunciation

    clip = tmp_path / 'note.ogg'
    clip.write_bytes(b'fixture audio')
    utterance = {'id': 'voice1', 'ts': time.time(), 'raw_text': 'I think so. Are you sure?', 'text': 'I think so.'}
    _pronunciation(rt, utterance, str(clip), [], None)
    _pronunciation(rt, utterance, str(clip), [], None)
    assert 'pronunciation' not in utterance
    assert queue.latest() == []
    clip.unlink()
    assert queue.process(rt.pronunciation) == []  # never score the ASR transcript
    queue.confirm("voice1", [{"term": "think", "start": 0.1, "end": 0.5}])
    report = queue.process(rt.pronunciation)
    assert len(report) == 1 and report[0]['target'] == 'think'
    assert report[0]['score'] == 85
    assert 'Confirmed target: think' in format_report(report)
    assert utterance['raw_text'] not in format_report(report)
    assert format_report([]) == ''
    assert queue.process(rt.pronunciation) == []
    assert DailyQueue(queue.path).latest() == report
    import sqlite3
    from contextlib import closing
    with closing(sqlite3.connect(queue.path)) as db:
        assert db.execute('select audio, note from clips').fetchone() == (None, '')
    tools = Tools(rt, lambda *args: None, lambda *args: '{}')
    practice = tools.command('practice')
    assert 'think' in practice and 'I think so. Are you sure?' not in practice
    assert rt.practice_target() is None
    coach = tools.command('coach')
    assert 'No prompt reviewed yet' in coach
    assert 'Pronunciation (latest local batch)' in coach and '85/100' in coach


def test_unsuccessful_engine_keeps_audio_for_retry(tmp_path):
    queue = DailyQueue(tmp_path / 'queue.sqlite3')
    clip = tmp_path / 'note.ogg'
    clip.write_bytes(b'fixture audio')
    queue.save(str(clip), {'id': 'voice2', 'raw_text': 'I think so.'}, [], language='en', accent='en-us')

    queue.confirm('voice2', [{'term': 'think', 'start': 0.1, 'end': 0.5}])

    class MissingEngine:
        def analyze(self, *args, **kwargs):
            return {'intonation': {'ending': 'fall'}}

    import pytest
    with pytest.raises(RuntimeError, match='still queued'):
        queue.process(MissingEngine())
    assert queue.latest() == []
    assert len(queue.process(Analyzer())) == 1


def test_daily_command_writes_prompt_only_or_combined_report(tmp_path, monkeypatch, capsys):
    import stat
    import sys
    from saywhat import pronunciation
    from saywhat.daily import main
    from saywhat.shared_state import SharedCoachingStore

    history = tmp_path / 'coaching.json'
    reports = tmp_path / 'reports'
    now = int(time.time())
    SharedCoachingStore(history).set('prompt_reviews', [
        {'ts': now, 'score': 78, 'habits': ['fillers'], 'nuance': ['mixed_intent'], 'text': 'private prompt text'},
        {'ts': now - 90000, 'score': 12, 'habits': []},
    ])
    command = ['daily.py', '--coaching-store', str(history), '--report-dir', str(reports)]
    monkeypatch.setattr(sys, 'argv', command)
    main()
    output = capsys.readouterr().out
    assert 'Separate the objectives' in output and 'Pronunciation' not in output
    assert 'private prompt text' not in output and 'Filler words' not in output
    (file,) = reports.glob('*.txt')
    assert file.read_text() == output and stat.S_IMODE(file.stat().st_mode) == 0o600

    clip = tmp_path / 'note.ogg'
    clip.write_bytes(b'fixture audio')
    queue = DailyQueue(tmp_path / 'queue.sqlite3')
    queue.save(str(clip), {'id': 'voice', 'raw_text': 'I think so. Are you sure?'}, [], language='en', accent='en-us')
    queue.confirm('voice', [{'term': 'think', 'start': 0.1, 'end': 0.5}])
    monkeypatch.setattr(pronunciation, 'PronunciationAnalyzer', Analyzer)
    monkeypatch.setattr(sys, 'argv', command + [str(queue.path)])
    main()
    output = capsys.readouterr().out
    assert 'Separate the objectives' in output and 'Sound match: 85/100' in output
    assert 'Confirmed target: think' in output and 'I think so. Are you sure?' not in output
    assert sorted(p.read_text() for p in reports.glob('*.txt')) == sorted([file.read_text(), output])
