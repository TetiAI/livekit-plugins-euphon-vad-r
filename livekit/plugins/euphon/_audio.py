"""Cuts incoming audio into the model's 20 ms frames."""

from __future__ import annotations

import numpy as np

from livekit import rtc
from livekit.agents.utils.audio import downmix_to_mono

SAMPLE_RATE = 16000
FRAME = 320  # 20 ms


class Framer:
    """Any rate in, 20 ms frames of 16 kHz mono float32 out."""

    def __init__(self) -> None:
        self._rate: int | None = None
        self._resampler: rtc.AudioResampler | None = None
        self._rest = np.zeros(0, dtype=np.int16)

    def push(self, frame: rtc.AudioFrame) -> list[np.ndarray]:
        frame = downmix_to_mono(frame)
        if frame.sample_rate != self._rate:
            self._rate = frame.sample_rate
            self._resampler = (
                rtc.AudioResampler(frame.sample_rate, SAMPLE_RATE, quality=rtc.AudioResamplerQuality.QUICK)
                if frame.sample_rate != SAMPLE_RATE
                else None
            )
        parts = [frame] if self._resampler is None else self._resampler.push(frame)
        pcm = np.concatenate([self._rest, *(np.frombuffer(p.data, dtype=np.int16) for p in parts)])
        n = len(pcm) // FRAME
        self._rest = pcm[n * FRAME :]
        audio = pcm[: n * FRAME].astype(np.float32) / 32768.0
        return [audio[i * FRAME : (i + 1) * FRAME] for i in range(n)]
