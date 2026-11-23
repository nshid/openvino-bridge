"""Check timed Whisper label formatting and conservative speaker turn semantics."""

from types import SimpleNamespace
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from effects.transcription.whisper_worker import label_segments
from effects.transcription.speaker_matcher import SpeakerProfiles, turn_ranges
import numpy as np


def test_plain_and_speaker_turns():
    segments = [SimpleNamespace(t0=0, t1=125, text=" Hello "),
                SimpleNamespace(t0=125, t1=250, text=" again "),
                SimpleNamespace(t0=250, t1=390, text=" Reply ")]
    assert [x["text"] for x in label_segments(segments, [False, True, False], speakers=False)] == [
        "Hello", "again", "Reply"]
    labeled = label_segments(segments, [False, True, False], speakers=True, prefix="Speaker")
    assert [x["text"] for x in labeled] == [
        "Speaker 1: Hello", "Speaker 1: again", "Speaker 2: Reply"]
    assert labeled[0]["start"] == 0.0 and labeled[0]["end"] == 1.25
    assert labeled[-1]["end"] == 3.9
    four = [SimpleNamespace(t0=i * 100, t1=(i + 1) * 100, text="word")
            for i in range(4)]
    assert [x["text"] for x in label_segments(four, [True] * 4, speakers=True)] == [
        "Speaker 1: word", "Speaker 2: word", "Speaker 3: word", "Speaker 4: word"]


def test_invalid_turns_and_timestamps():
    try:
        label_segments([SimpleNamespace(t0=0, t1=1, text="x")], [], speakers=True)
        assert False
    except ValueError:
        pass
    try:
        label_segments([SimpleNamespace(t0=2, t1=1, text="x")], [False], speakers=False)
        assert False
    except ValueError:
        pass


def test_returning_speaker_and_uncertainty():
    assert turn_ranges([False, True, True, False]) == [range(0, 2), range(2, 3), range(3, 4)]
    profiles = SpeakerProfiles()
    assert profiles.assign(np.array([1.0, 0.0]))[0] == 1
    assert profiles.assign(np.array([0.0, 1.0]))[0] == 2
    assert profiles.assign(np.array([-1.0, 0.0]))[0] == 3
    assert profiles.assign(np.array([0.99, 0.1]))[0] == 1
    assert profiles.assign(np.array([0.7, 0.7]))[0] is None
    assert profiles.match_short(np.array([0.55, 0.83]))[0] == 2
    assert profiles.match_short(np.array([0.7, 0.7]))[0] is None
    segments = [SimpleNamespace(t0=0, t1=150, text="Hi"),
                SimpleNamespace(t0=150, t1=300, text="Hello")]
    labels = label_segments(segments, [True, False], speakers=True,
                            speaker_ids=[1, None])
    assert [label["text"] for label in labels] == ["Speaker 1: Hi", "Speaker ?: Hello"]


if __name__ == "__main__":
    test_plain_and_speaker_turns()
    test_invalid_turns_and_timestamps()
    test_returning_speaker_and_uncertainty()
    print("Whisper label formatting: OK")
