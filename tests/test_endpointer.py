from voxsight.config import Config
from voxsight.vad import Endpointer, Event


def drive(ep, pattern, audible=False):
    """pattern: list of (probability, number_of_32ms_windows)."""
    events = []
    for prob, n in pattern:
        for _ in range(n):
            events += ep.process(prob, audible)
    return events


def test_speculates_before_committing():
    ep = Endpointer(Config())
    assert drive(ep, [(0.9, 20), (0.0, 3)]) == [Event.SPEECH_START, Event.SPECULATE]
    assert drive(ep, [(0.0, 7)]) == [Event.ENDPOINT]
    assert not ep.in_speech


def test_pause_cancels_speculation():
    ep = Endpointer(Config())
    events = drive(ep, [(0.9, 20), (0.0, 5), (0.9, 5)])
    assert events == [Event.SPEECH_START, Event.SPECULATE, Event.RESUME]
    assert ep.in_speech


def test_short_noise_is_discarded():
    ep = Endpointer(Config())
    assert drive(ep, [(0.9, 3), (0.0, 12)]) == [Event.SPEECH_START, Event.DISCARD]


def test_single_window_click_is_ignored():
    assert drive(Endpointer(Config()), [(0.99, 1), (0.0, 20)]) == []


def test_barge_in_needs_higher_confidence():
    assert drive(Endpointer(Config()), [(0.55, 10)], audible=True) == []
    assert drive(Endpointer(Config()), [(0.55, 10)]) == [Event.SPEECH_START]
