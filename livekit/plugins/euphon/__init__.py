"""Euphon VAD-R plugin for LiveKit Agents: voice activity and end of turn from audio.

See https://huggingface.co/tetiai/euphon-vad-r for the model.
"""

from livekit.agents import Plugin

from .log import logger
from .turn_detector import TurnDetector
from .vad import VAD, VADStream
from .version import __version__

__all__ = ["VAD", "TurnDetector", "VADStream", "__version__"]


class EuphonPlugin(Plugin):
    def __init__(self) -> None:
        super().__init__(__name__, __version__, __package__, logger)

    def download_files(self) -> None:
        from euphon_vadr.assets import fetch_model

        fetch_model()


Plugin.register_plugin(EuphonPlugin())
