"""End-of-turn detection from audio with Euphon VAD-R."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
from euphon_vadr import Listener
from euphon_vadr.events import BACKCHANNEL, END_OF_TURN, SPEECH_START

from livekit import rtc
from livekit.agents import utils
from livekit.agents.language import LanguageCode
from livekit.agents.llm import ChatContext
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, APIConnectOptions
from livekit.agents.utils import aio
from livekit.agents.voice.turn import TurnDetectionEvent

from ._audio import FRAME, Framer
from .log import logger
from .vad import open_listener


class TurnDetector(rtc.EventEmitter[Literal["backchannel"]]):
    """Decides from the user's voice, without a transcript, whether they have finished.

    Example::

        session = AgentSession(
            vad=ctx.proc.userdata["vad"],
            turn_handling={
                "turn_detection": euphon_vad_r.TurnDetector(),
                "endpointing": {"min_delay": 0.3, "max_delay": 1.5},
            },
            ...
        )

    The prediction arrives when the model decides: by default after 0.6 s of silence, as soon as
    the probability reaches the calibrated threshold. ``max_delay`` is how long LiveKit waits
    when the model thinks the user has not finished; the published results use 1.5 s.

    It also says when a short reaction ("mm-hm") fits while the user goes on speaking::

        detector.on("backchannel", lambda ev: ...)   # ev.t, ev.data["probability"]

    The model gives the moment, the application chooses the words and plays them. The event never
    comes while the agent speaks. ``options={"reaction_rate": "low"}`` makes it rarer, "off" stops it.
    """

    def __init__(
        self,
        *,
        model_path: str | Path | None = None,
        variant: str = "int8",
        options: dict[str, Any] | None = None,
    ) -> None:
        """Load the model (downloaded from Hugging Face the first time). It is blocking.

        Args:
            model_path: Local ONNX file, instead of the published model.
            variant: ``int8`` or ``fp32``, when the model is downloaded.
            options: Decision settings that replace the calibrated ones, e.g.
                ``{"eot_min_silence_ms": 400, "eot_threshold": 0.47}``.
        """
        super().__init__()
        self._source = (model_path, variant, options)
        self._threshold = open_listener(*self._source).logic.cfg.eot_threshold

    @property
    def model(self) -> str:
        return "euphon-vad-r"

    @property
    def provider(self) -> str:
        return "TetiAI"

    @property
    def threshold(self) -> float:
        """Probability from which the turn is considered finished."""
        return self._threshold

    def stream(self, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS) -> TurnDetectorStream:
        return TurnDetectorStream(self, open_listener(*self._source))


class TurnDetectorStream:
    """The detector of one session. LiveKit pushes the user's audio and asks for predictions."""

    def __init__(self, detector: TurnDetector, listener: Listener) -> None:
        self._detector = detector
        self._listener = listener
        self._ended: float | None = None  # p(end of turn) when the model closed the turn
        self._agent_speaking = False
        self._request: asyncio.Future[TurnDetectionEvent] | None = None
        self._audio_ch = aio.Chan[rtc.AudioFrame | None]()  # None: the turn was committed
        self._task = asyncio.create_task(self._main_task())

    # -- what LiveKit reads

    @property
    def model(self) -> str:
        return self._detector.model

    @property
    def provider(self) -> str:
        return self._detector.provider

    @property
    def is_fallback(self) -> bool:
        return False

    @property
    def prediction_timeout(self) -> float:
        return self._listener.logic.cfg.eot_max_silence_ms / 1000 + 0.5

    async def unlikely_threshold(self, language: LanguageCode | None) -> float | None:
        return self._detector.threshold

    async def backchannel_threshold(self, language: LanguageCode | None) -> float | None:
        return None

    async def supports_language(self, language: LanguageCode | None) -> bool:
        return True  # audio only: the language is never an input

    # -- predictions

    def predict(self, chat_ctx: ChatContext | None = None) -> asyncio.Future[TurnDetectionEvent]:
        """A future that resolves when the model decides. The chat context is not used."""
        self.cancel_inference()
        self._request = asyncio.get_running_loop().create_future()
        request = self._request
        if self._audio_ch.closed or self._task.done():
            self._resolve(1.0)
        elif self._ended is not None:
            self._resolve(self._ended)
        elif not self._listener.turn_open and not self._listener.logic.s.in_speech:
            # the session's VAD heard speech that the model did not
            self._resolve(float(self._listener.probabilities.get("eot", 1.0)))
        return request

    def cancel_inference(self, *, timed_out: bool = False) -> None:
        self._resolve(0.0)

    def _resolve(self, probability: float) -> None:
        request, self._request = self._request, None
        if request is not None and not request.done():
            request.set_result(
                TurnDetectionEvent(
                    type="eot_prediction", end_of_turn_probability=probability, last_speaking_time=time.time()
                )
            )

    # -- audio

    def push_audio(self, frame: rtc.AudioFrame) -> None:
        if not self._audio_ch.closed:
            self._audio_ch.send_nowait(frame)

    def flush(self, reason: str | None = None) -> None:
        """The turn was committed or cleared. The model keeps its memory of the conversation."""
        if not self._audio_ch.closed:
            self._audio_ch.send_nowait(None)
        self.cancel_inference()

    def on_start_of_agent_speech(self, started_at: float) -> None:
        self._agent_speaking = True

    def on_end_of_agent_speech(self, ended_at: float) -> None:
        self._agent_speaking = False

    def on_start_of_user_speech(self, started_at: float, *, new_turn: bool) -> None: ...

    def on_end_of_user_speech(self, ended_at: float) -> None: ...

    def end_input(self) -> None:
        self.flush()
        self._audio_ch.close()

    async def aclose(self) -> None:
        self.cancel_inference()
        self._audio_ch.close()
        await aio.cancel_and_wait(self._task)

    @utils.log_exceptions(logger=logger)
    async def _main_task(self) -> None:
        loop = asyncio.get_running_loop()
        framer = Framer()
        silent = np.zeros(FRAME, dtype=np.float32)
        try:
            async for item in self._audio_ch:
                if item is None:
                    self._listener.close_turn()
                    self._ended = None
                    continue
                for x in framer.push(item):
                    for event in await loop.run_in_executor(None, self._listener.push, x, silent):
                        if event.type == SPEECH_START:
                            self._ended = None
                        elif event.type == END_OF_TURN:
                            self._ended = event.data["probability"]
                            self._resolve(self._ended)
                        elif event.type == BACKCHANNEL and not self._agent_speaking:
                            self._detector.emit("backchannel", event)
        finally:
            self._resolve(1.0)  # never leave the session waiting: it commits after min_delay
