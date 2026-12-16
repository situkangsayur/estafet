"""estafet: run models larger than VRAM with weights in CPU RAM and compute on the GPU."""
from .core import StreamLayers, StreamStats, find_layer_list, stream_model

__version__ = "0.2.0"
__all__ = ["StreamLayers", "StreamStats", "find_layer_list", "stream_model", "__version__"]
