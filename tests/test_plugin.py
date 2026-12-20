"""The plugin with scripted probabilities instead of the model: the level of the audio says what the
model would answer; the decision rules are the real ones."""

import asyncio

import numpy as np
import pytest
from euphon_vadr import LogicConfig
from euphon_vadr.logic import EventLogic

from livekit import rtc
from livekit.agents.vad import VADEventType
from livekit.agents.voice.turn import _StreamingTurnDetector, _StreamingTurnDetectorStream
from livekit.plugins import euphon_vad_r
from livekit.plugins.euphon_vad_r import turn_detector, vad
from livekit.plugins.euphon_vad_r._audio import Framer

QUIET, HESITATES, STORY, TALK = 0, 1000, 5000, 8000
MODEL = {QUIET: (0.02, 0.9), HESITATES: (0.02, 0.1), STORY: (0.95, 0.0), TALK: (0.95, 0.0)}


class ScriptedListener:
    def __init__(self, options=None):
        self.logic = EventLogic(LogicConfig(**{"eot_threshold": 0.35, "eot_min_silence_ms": 600, **(options or {})}))
        self.probabilities = {}

    @property
    def turn_open(self):
        return self.logic.s.turn_open

    def close_turn(self):
        self.logic.close_turn()

    def reset(self):
        self.logic.reset()

    def frame_outputs(self, user, agent):
        assert len(user) == len(agent) == 320
        speech, eot = MODEL[round(float(np.abs(user).max()) * 32768 / 1000) * 1000]
        return {"vad": speech, "eot": eot, "barge_in": 0.0, "backchannel": 0.9 if speech > 0.5 and np.abs(user).max() < 0.2 else 0.0, "para": np.zeros(4)}

    def push(self, user, agent):
        self.probabilities = self.frame_outputs(user, agent)
        return self.logic.step(self.probabilities, False)


@pytest.fixture(autouse=True)
def scripted(monkeypatch):
    def open_listener(path, variant, options=None):
        return ScriptedListener(options)

    monkeypatch.setattr(vad, "open_listener", open_listener)
    monkeypatch.setattr(turn_detector, "open_listener", open_listener)


def audio(*script, rate=16000, channels=1, chunk=0.01):
    for seconds, level in script:
        for _ in range(round(seconds / chunk)):
            n = round(rate * chunk)
            yield rtc.AudioFrame(np.full(n * channels, level, dtype=np.int16).tobytes(), rate, channels, n)


async def vad_events(stream):
    stream.end_input()
    return [e async for e in stream]


async def test_vad_segments_and_their_audio():
    stream = euphon_vad_r.VAD.load().stream()
    for f in audio((1.0, QUIET), (1.0, TALK), (0.3, QUIET), (0.5, TALK), (1.0, QUIET)):
        stream.push_frame(f)
    events = await vad_events(stream)
    marks = [e for e in events if e.type != VADEventType.INFERENCE_DONE]
    assert [e.type for e in marks] == [VADEventType.START_OF_SPEECH, VADEventType.END_OF_SPEECH]
    start, end = marks
    assert start.timestamp == pytest.approx(1.06) and start.speech_duration == pytest.approx(0.06)
    assert end.timestamp == pytest.approx(2.8 + 0.56, abs=0.021)  # the 0.3 s pause does not split the segment
    assert end.speech_duration == pytest.approx(1.8, abs=0.05)
    assert end.silence_duration == pytest.approx(0.55, abs=0.021)
    assert end.frames[0].duration == pytest.approx(0.5 + 1.8 + 0.55, abs=0.08)  # padding, speech, silence
    assert sum(e.type == VADEventType.INFERENCE_DONE for e in events) == 190
    await stream.aclose()


async def test_vad_flush_is_a_hard_boundary():
    stream = euphon_vad_r.VAD.load().stream()
    for f in audio((0.5, TALK)):
        stream.push_frame(f)
    stream.flush()
    for f in audio((1.0, QUIET), (0.5, TALK)):
        stream.push_frame(f)
    kinds = [e.type for e in await vad_events(stream) if e.type != VADEventType.INFERENCE_DONE]
    assert kinds == [VADEventType.START_OF_SPEECH] * 2
    await stream.aclose()


@pytest.mark.parametrize(("rate", "channels"), [(48000, 1), (24000, 1), (48000, 2), (8000, 1)])
def test_any_input_format(rate, channels):
    framer, out = Framer(), []
    for f in audio((1.0, TALK), rate=rate, channels=channels):
        out += framer.push(f)
    assert 46 <= len(out) <= 50 and all(len(x) == 320 for x in out)
    assert np.abs(out[25]).mean() == pytest.approx(TALK / 32768, rel=0.05)


async def settle(stream):
    for _ in range(4000):
        await asyncio.sleep(0.005)
        if stream._audio_ch.empty():
            await asyncio.sleep(0.02)
            return


async def test_detector_is_what_livekit_expects():
    detector = euphon_vad_r.TurnDetector()
    assert isinstance(detector, _StreamingTurnDetector)
    stream = detector.stream()
    assert isinstance(stream, _StreamingTurnDetectorStream)
    assert await stream.unlikely_threshold(None) == 0.35
    assert stream.prediction_timeout >= 1.5
    await stream.aclose()


async def test_prediction_comes_when_the_model_decides():
    stream = euphon_vad_r.TurnDetector().stream()
    for f in audio((1.0, TALK), (0.4, QUIET)):
        stream.push_audio(f)
    await settle(stream)
    request = stream.predict()
    await asyncio.sleep(0)
    assert not request.done()  # 0.4 s of silence: too early
    for f in audio((0.3, QUIET)):
        stream.push_audio(f)
    event = await asyncio.wait_for(request, 2)
    assert event.end_of_turn_probability == pytest.approx(0.9)
    assert (await asyncio.wait_for(stream.predict(), 2)).end_of_turn_probability == pytest.approx(0.9)  # asked late
    await stream.aclose()


async def test_hesitation_is_not_an_end_of_turn():
    stream = euphon_vad_r.TurnDetector().stream()
    for f in audio((1.0, TALK), (0.3, HESITATES)):
        stream.push_audio(f)
    await settle(stream)
    request = stream.predict()
    for f in audio((1.0, HESITATES)):
        stream.push_audio(f)
    await settle(stream)
    assert not request.done()
    for f in audio((0.3, HESITATES)):
        stream.push_audio(f)
    event = await asyncio.wait_for(request, 2)
    assert event.end_of_turn_probability < await stream.unlikely_threshold(None)  # LiveKit waits max_delay
    await stream.aclose()


async def test_turns_follow_each_other_and_nothing_hangs():
    stream = euphon_vad_r.TurnDetector().stream()
    for _ in range(2):
        for f in audio((0.5, TALK), (0.7, QUIET)):
            stream.push_audio(f)
        await settle(stream)
        assert (await asyncio.wait_for(stream.predict(), 2)).end_of_turn_probability > 0.35
        stream.flush(reason="turn committed")
        await settle(stream)
    for f in audio((0.5, TALK), (0.3, QUIET)):
        stream.push_audio(f)
    await settle(stream)
    waiting = stream.predict()
    assert not waiting.done()
    stream.cancel_inference()  # the user speaks again
    assert waiting.result().end_of_turn_probability == 0.0
    last = stream.predict()
    await stream.aclose()
    assert last.done()


def test_the_model_is_read_once_per_process(monkeypatch):
    calls = []
    monkeypatch.setattr(vad, "fetch_model", lambda variant: calls.append(variant) or "model.onnx")
    monkeypatch.setattr(vad, "open_session", lambda path: object())
    vad.shared_session.cache_clear()
    assert vad.shared_session(None, "int8") is vad.shared_session(None, "int8")
    vad.shared_session.cache_clear()
    assert calls == ["int8"]


async def test_reactions_while_the_user_speaks_but_never_over_the_agent():
    detector, heard = euphon_vad_r.TurnDetector(), []
    detector.on("backchannel", heard.append)
    stream = detector.stream()
    for f in audio((6.0, STORY)):
        stream.push_audio(f)
    await settle(stream)
    assert [round(e.t, 1) for e in heard] == [2.1, 4.6]  # not in the first 2 s, then 2.5 s apart
    assert heard[0].data["probability"] == pytest.approx(0.9)
    stream.on_start_of_agent_speech(0.0)
    for f in audio((4.0, STORY)):
        stream.push_audio(f)
    await settle(stream)
    assert len(heard) == 2
    await stream.aclose()


@pytest.mark.skipif(not __import__("os").environ.get("EUPHON_BCR_DIR"), reason="EUPHON_BCR_DIR not set")
async def test_the_backchannel_event_says_which_reaction():
    detector, heard = euphon_vad_r.TurnDetector(reactions={"repo": __import__("os").environ["EUPHON_BCR_DIR"]}), []
    detector.on("backchannel", heard.append)
    detector.user_turn_ended()
    detector.user_said("My dad is in the hospital.", final=True)
    stream = detector.stream()
    for f in audio((3.0, STORY)):
        stream.push_audio(f)
    await settle(stream)
    assert heard and heard[0].data["reaction"] == "empathy"
    await stream.aclose()
