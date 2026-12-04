"""TokTalk: talking-head (FLAME) animation from Qwen3-Omni speech tokens.

Main entry points:

* :class:`toktalk.TokTalkPipeline` -- offline codec tokens -> FLAME parameters -> MP4.
* :class:`toktalk.streaming.AvatarStream` -- incremental speech + face from live codec frames.
* :class:`toktalk.qwen.StreamingOmniGenerator` -- streaming text/codec output of Qwen3-Omni.
* ``python -m toktalk.realtime`` -- realtime web demo.
"""

from toktalk.config import TokTalkConfig
from toktalk.pipeline import TokTalkPipeline

__version__ = "0.1.0"
__all__ = ["TokTalkConfig", "TokTalkPipeline", "__version__"]
