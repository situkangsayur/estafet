"""Layer streaming: weights live in CPU RAM, compute stays on the GPU.

Each streamed layer keeps all of its parameters in one flat, pinned CPU buffer. A small
ring of GPU slots (two by default) holds the layers that are about to run. When layer ``i``
starts, its weights are already in a slot; at the same moment the copy of the next layer is
queued on a separate CUDA stream, so PCIe transfer overlaps with computation. After the
layer finishes, its parameters point back to the CPU buffer and the slot is reused.

The model's own forward code is untouched. Streaming is done with forward pre/post hooks
that swap the storage of the layer's parameters, so any architecture that keeps its blocks
in an ``nn.ModuleList`` works, including models with custom heads.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


def find_layer_list(model: nn.Module) -> tuple[nn.Module, str, nn.ModuleList]:
    """Return ``(parent, attribute, layers)`` for the largest ``nn.ModuleList`` in ``model``.

    In a Transformer this is the stack of blocks, which holds almost all parameters.
    """
    best = None
    for mod in model.modules():
        for cname, child in mod.named_children():
            if isinstance(child, nn.ModuleList) and len(child) > 1:
                n = sum(p.numel() for p in child.parameters())
                if best is None or n > best[0]:
                    best = (n, mod, cname, child)
    if best is None:
        raise ValueError("no nn.ModuleList of layers found in the model")
    return best[1], best[2], best[3]


class _LayerStore:
    """All parameters of one layer packed into a single flat pinned CPU tensor."""

    def __init__(self, layer: nn.Module, device: torch.device):
        params = list(layer.parameters())
        dtypes = {p.dtype for p in params}
        if len(dtypes) != 1:
            raise ValueError(f"layer mixes dtypes {dtypes}; cast the model to one dtype first")
        self.dtype = params[0].dtype
        self.numel = sum(p.numel() for p in params)
        self.cpu = torch.empty(self.numel, dtype=self.dtype, pin_memory=True)
        self.slices: list[tuple[nn.Parameter, int, int]] = []
        off = 0
        for p in params:
            n = p.numel()
            self.cpu[off:off + n].copy_(p.data.reshape(-1))
            p.data = self.cpu[off:off + n].view(p.shape)  # releases the original storage
            p.requires_grad_(False)
            self.slices.append((p, off, n))
            off += n
        # buffers (if any) are small: keep them on the GPU permanently
        for name, buf in list(layer.named_buffers()):
            owner = layer.get_submodule(name.rsplit(".", 1)[0]) if "." in name else layer
            owner._buffers[name.rsplit(".", 1)[-1]] = buf.to(device)

    @property
    def nbytes(self) -> int:
        return self.numel * self.cpu.element_size()

    def point_to(self, flat: torch.Tensor) -> None:
        for p, off, n in self.slices:
            p.data = flat[off:off + n].view(p.shape)

    def point_to_cpu(self) -> None:
        self.point_to(self.cpu)


@dataclass
class StreamStats:
    layers_total: int
    layers_resident: int
    layers_streamed: int
    slot_bytes: int
    cpu_bytes: int
    bytes_moved: int


class StreamLayers:
    """Stream a stack of layers from pinned CPU memory to a ring of GPU slots.

    Args:
        layers: the ``nn.ModuleList`` of blocks.
        device: CUDA device used for compute.
        resident_layers: number of leading layers kept on the GPU (never streamed).
        n_slots: GPU slots for streamed layers; 2 or more lets transfer overlap compute.
    """

    def __init__(self, layers: nn.ModuleList, device="cuda", resident_layers: int = 0, n_slots: int = 2):
        if not torch.cuda.is_available():
            raise RuntimeError("estafet needs a CUDA device")
        self.device = torch.device(device)
        self.layers = layers
        self.resident = set(range(min(max(resident_layers, 0), len(layers))))
        self.stream_ids = [i for i in range(len(layers)) if i not in self.resident]
        self._pos = {i: k for k, i in enumerate(self.stream_ids)}
        self.stores: dict[int, _LayerStore] = {}
        for i, layer in enumerate(layers):
            if i in self.resident:
                layer.to(self.device)
                for p in layer.parameters():
                    p.requires_grad_(False)
            else:
                self.stores[i] = _LayerStore(layer, self.device)
        self.n_slots = max(1, min(n_slots, len(self.stream_ids))) if self.stream_ids else 0
        max_numel = max((s.numel for s in self.stores.values()), default=0)
        dtype = next(iter(self.stores.values())).dtype if self.stores else torch.bfloat16
        self.slots = [torch.empty(max_numel, dtype=dtype, device=self.device) for _ in range(self.n_slots)]
        self.slot_layer = [-1] * self.n_slots
        self.copy_stream = torch.cuda.Stream(self.device)
        self.ready = [torch.cuda.Event() for _ in range(self.n_slots)]
        self.free = [torch.cuda.Event() for _ in range(self.n_slots)]
        for e in self.free:
            e.record(torch.cuda.current_stream(self.device))
        self.bytes_moved = 0
        self._handles = []
        for i in self.stores:
            self._handles.append(layers[i].register_forward_pre_hook(self._make_pre(i)))
            self._handles.append(layers[i].register_forward_hook(self._make_post(i)))
        if self.stream_ids:
            self._load(self.stream_ids[0])

    # ------------------------------------------------------------------ internals
    def _slot_of(self, i: int) -> int:
        return self._pos[i] % self.n_slots

    def _next(self, i: int) -> int:
        return self.stream_ids[(self._pos[i] + 1) % len(self.stream_ids)]

    def _load(self, i: int) -> None:
        s = self._slot_of(i)
        if self.slot_layer[s] == i:
            return
        st = self.stores[i]
        with torch.cuda.stream(self.copy_stream):
            self.copy_stream.wait_event(self.free[s])  # never overwrite a slot still in use
            self.slots[s][: st.numel].copy_(st.cpu, non_blocking=True)
            self.ready[s].record(self.copy_stream)
        self.slot_layer[s] = i
        self.bytes_moved += st.nbytes

    def _make_pre(self, i: int):
        def pre(module, args):
            if torch.is_grad_enabled():
                raise RuntimeError("estafet streams weights for inference only; wrap calls in torch.no_grad()")
            self._load(i)
            s = self._slot_of(i)
            torch.cuda.current_stream(self.device).wait_event(self.ready[s])
            self.stores[i].point_to(self.slots[s][: self.stores[i].numel])
            nxt = self._next(i)
            if self.n_slots > 1 and self._slot_of(nxt) != s:
                self._load(nxt)  # prefetch while this layer computes
        return pre

    def _make_post(self, i: int):
        def post(module, args, output):
            s = self._slot_of(i)
            self.free[s].record(torch.cuda.current_stream(self.device))
            self.stores[i].point_to_cpu()
            if self.n_slots == 1:
                self._load(self._next(i))
            return output
        return post

    # ------------------------------------------------------------------ public
    def stats(self) -> StreamStats:
        return StreamStats(
            layers_total=len(self.layers),
            layers_resident=len(self.resident),
            layers_streamed=len(self.stream_ids),
            slot_bytes=sum(t.numel() * t.element_size() for t in self.slots),
            cpu_bytes=sum(s.nbytes for s in self.stores.values()),
            bytes_moved=self.bytes_moved,
        )

    def remove(self) -> None:
        """Remove the hooks. Streamed parameters stay in pinned CPU memory."""
        for h in self._handles:
            h.remove()
        self._handles.clear()


def _free_vram_bytes(device: torch.device) -> int:
    free, _ = torch.cuda.mem_get_info(device)
    return free


def stream_model(model: nn.Module, device="cuda", resident_layers: int | str = 0, n_slots: int = 2,
                 reserve_gb: float = 2.0) -> nn.Module:
    """Move everything except the layer stack to the GPU and stream the layers from CPU RAM.

    Args:
        model: a model loaded on the CPU in a single dtype (e.g. bf16).
        device: CUDA device for compute.
        resident_layers: int, or ``"auto"`` to keep as many leading layers on the GPU as fit
            after the slots, leaving ``reserve_gb`` free for activations.
        n_slots: GPU slots for streamed layers.
        reserve_gb: VRAM kept free for activations when ``resident_layers="auto"``.

    Returns the same model, with ``model.estafet`` holding the :class:`StreamLayers` instance.
    """
    device = torch.device(device)
    parent, attr, layers = find_layer_list(model)
    setattr(parent, attr, nn.ModuleList())  # detach so .to() leaves the layers on the CPU
    model.to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    setattr(parent, attr, layers)
    if resident_layers == "auto":
        per_layer = max(sum(p.numel() * p.element_size() for p in layer.parameters()) for layer in layers)
        budget = _free_vram_bytes(device) - int(reserve_gb * 2**30) - n_slots * per_layer
        resident_layers = max(0, min(len(layers) - n_slots, budget // per_layer))
    model.estafet = StreamLayers(layers, device=device, resident_layers=int(resident_layers), n_slots=n_slots)
    return model
