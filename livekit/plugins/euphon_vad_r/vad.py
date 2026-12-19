"""Voice activity detection with Euphon VAD-R."""

from __future__ import annotations

import asyncio
import time
import weakref
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from euphon_vadr import Listener
from euphon_vadr.assets import fetch_model
from euphon_vadr.listener import open_session

from livekit import agents, rtc
from livekit.agents.types import NOT_GIVEN, NotGivenOr
from livekit.agents.utils import is_given
from livekit.agents.vad import VADEvent, VADEventType

from ._audio import FRAME, SAMPLE_RATE, Framer
from .log import logger

WINDOW = FRAME / SAMPLE_RATE


@dataclass
class _VADOptions:
    min_speech_duration: float
    min_silence_duration: float
    prefix_padding_duration: float
    max_buffered_speech: float
    activation_threshold: float
    deactivation_threshold: float


@lru_cache(maxsize=4)
def shared_session(model_path: str | Path | None, variant: str):
    """The model, opened once per process and shared by all its conversations.

    Hugging Face is asked for the current version here, so once per process too.
    """
    return open_session(model_path or fetch_model(variant=variant))


def open_listener(model_path: str | Path | None, variant: str, options: dict[str, Any] | None = None) -> Listener:
    return Listener(shared_session(model_path, variant), options=options)


class VAD(agents.vad.VAD):
    """Euphon VAD-R as a LiveKit VAD. Create it with ``VAD.load()``."""

    @classmethod
    def load(
        cls,
        *,
        min_speech_duration: float = 0.06,
        min_silence_duration: float = 0.55,
        prefix_padding_duration: float = 0.5,
        max_buffered_speech: float = 60.0,
        activation_threshold: float = 0.5,
        deactivation_threshold: float = 0.35,
        model_path: str | Path | None = None,
        variant: str = "int8",
    ) -> VAD:
        """Load the model (downloaded from Hugging Face the first time).

        It is blocking: call it in the ``prewarm`` function of the worker.

        Args:
            min_speech_duration: Seconds of speech before a segment starts.
            min_silence_duration: Seconds of silence before a segment ends.
            prefix_padding_duration: Audio kept before each segment, in seconds.
            max_buffered_speech: Longest segment kept in memory, in seconds.
            activation_threshold: Probability from which a frame is speech.
            deactivation_threshold: Probability below which a speech segment goes quiet.
            model_path: Local ONNX file, instead of the published model.
            variant: ``int8`` or ``fp32``, when the model is downloaded.
        """
        if not 0 < deactivation_threshold <= activation_threshold <= 1:
            raise ValueError("thresholds must satisfy 0 < deactivation <= activation <= 1")
        opts = _VADOptions(
            min_speech_duration=min_speech_duration,
            min_silence_duration=min_silence_duration,
            prefix_padding_duration=prefix_padding_duration,
            max_buffered_speech=max_buffered_speech,
            activation_threshold=activation_threshold,
            deactivation_threshold=deactivation_threshold,
        )
        return cls(opts=opts, model_path=model_path, variant=variant)

    def __init__(self, *, opts: _VADOptions, model_path: str | Path | None, variant: str) -> None:
        super().__init__(capabilities=agents.vad.VADCapabilities(update_interval=WINDOW))
        self._opts = opts
        self._source = (model_path, variant)
        open_listener(*self._source)  # load the model now, in prewarm, and not at the first call
        self._streams = weakref.WeakSet[VADStream]()

    @property
    def model(self) -> str:
        return "euphon-vad-r"

    @property
    def provider(self) -> str:
        return "ONNX"

    @property
    def min_silence_duration(self) -> float:
        return self._opts.min_silence_duration

    def stream(self) -> VADStream:
        stream = VADStream(self, self._opts, open_listener(*self._source))
        self._streams.add(stream)
        return stream

    def update_options(
        self,
        *,
        min_speech_duration: NotGivenOr[float] = NOT_GIVEN,
        min_silence_duration: NotGivenOr[float] = NOT_GIVEN,
        activation_threshold: NotGivenOr[float] = NOT_GIVEN,
        deactivation_threshold: NotGivenOr[float] = NOT_GIVEN,
    ) -> None:
        """Change the options, also for the streams already open."""
        if is_given(min_speech_duration):
            self._opts.min_speech_duration = min_speech_duration
        if is_given(min_silence_duration):
            self._opts.min_silence_duration = min_silence_duration
        if is_given(activation_threshold):
            self._opts.activation_threshold = activation_threshold
        if is_given(deactivation_threshold):
            self._opts.deactivation_threshold = deactivation_threshold


class VADStream(agents.vad.VADStream):
    def __init__(self, vad: VAD, opts: _VADOptions, listener: Listener) -> None:
        super().__init__(vad)
        self._opts = opts  # shared with the VAD, so update_options applies here too
        self._listener = listener

    @agents.utils.log_exceptions(logger=logger)
    async def _main_task(self) -> None:
        loop = asyncio.get_running_loop()
        silent = np.zeros(FRAME, dtype=np.float32)
        opts = self._opts
        framer = Framer()
        speaking = False
        speech = silence = 0.0  # published durations of the current segment
        run_speech = run_silence = 0.0  # consecutive speech or silence
        samples = 0
        buffer: deque[np.ndarray] = deque()
        slow_since = 0.0

        def windows(seconds: float) -> int:
            return max(1, round(seconds / WINDOW))

        def audio() -> rtc.AudioFrame:
            pcm = np.concatenate(buffer) if buffer else np.zeros(0, dtype=np.int16)
            return rtc.AudioFrame(pcm.tobytes(), SAMPLE_RATE, 1, len(pcm))

        async for item in self._input_ch:
            if isinstance(item, self._FlushSentinel):  # a hard boundary: start from scratch
                self._listener.reset()
                framer = Framer()
                speaking, speech, silence, run_speech, run_silence = False, 0.0, 0.0, 0.0, 0.0
                buffer.clear()
                continue
            for x in framer.push(item):
                start = time.perf_counter()
                out = await loop.run_in_executor(None, self._listener.frame_outputs, x, silent)
                took = time.perf_counter() - start
                slow_since = max(0.0, slow_since + took - WINDOW)
                if took > 0.2:
                    logger.warning("VAD inference is slower than realtime", extra={"delay": slow_since})

                p = float(out["vad"])
                samples += FRAME
                pcm = (x * 32768.0).astype(np.int16)
                if len(buffer) < windows(opts.max_buffered_speech + opts.prefix_padding_duration):
                    buffer.append(pcm)
                is_speech = p >= opts.activation_threshold or (speaking and p > opts.deactivation_threshold)
                if speaking:
                    speech += WINDOW
                else:
                    silence += WINDOW
                self._event_ch.send_nowait(
                    VADEvent(
                        type=VADEventType.INFERENCE_DONE,
                        samples_index=samples,
                        timestamp=samples / SAMPLE_RATE,
                        silence_duration=silence,
                        speech_duration=max(0.0, speech - (0.0 if is_speech else run_silence + WINDOW)),
                        probability=p,
                        inference_duration=took,
                        frames=[rtc.AudioFrame(pcm.tobytes(), SAMPLE_RATE, 1, FRAME)],
                        speaking=speaking,
                        raw_accumulated_silence=run_silence,
                        raw_accumulated_speech=run_speech,
                    )
                )
                if is_speech:
                    run_speech, run_silence = run_speech + WINDOW, 0.0
                    if not speaking and run_speech >= opts.min_speech_duration - 1e-6:
                        speaking, silence, speech = True, 0.0, run_speech
                        self._event_ch.send_nowait(
                            VADEvent(
                                type=VADEventType.START_OF_SPEECH,
                                samples_index=samples,
                                timestamp=samples / SAMPLE_RATE,
                                silence_duration=0.0,
                                speech_duration=speech,
                                frames=[audio()],
                                speaking=True,
                            )
                        )
                    continue
                run_speech, run_silence = 0.0, run_silence + WINDOW
                if speaking and run_silence >= opts.min_silence_duration - 1e-6:
                    speaking, silence = False, run_silence
                    self._event_ch.send_nowait(
                        VADEvent(
                            type=VADEventType.END_OF_SPEECH,
                            samples_index=samples,
                            timestamp=samples / SAMPLE_RATE,
                            silence_duration=silence,
                            speech_duration=max(0.0, speech - run_silence),
                            frames=[audio()],
                            speaking=False,
                        )
                    )
                    speech = 0.0
                if not speaking:  # keep only the padding for the next segment
                    while len(buffer) > windows(opts.prefix_padding_duration):
                        buffer.popleft()
