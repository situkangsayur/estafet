import copy

import pytest
import torch
import torch.nn as nn

from estafet import find_layer_list, stream_model

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.up = nn.Linear(d, 4 * d)
        self.down = nn.Linear(4 * d, d)

    def forward(self, x):
        return x + self.down(torch.nn.functional.gelu(self.up(self.norm(x))))


class Tiny(nn.Module):
    def __init__(self, d=64, n=6, vocab=100):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList(Block(d) for _ in range(n))
        self.head = nn.Linear(d, 3)

    def forward(self, ids):
        x = self.embed(ids)
        for layer in self.layers:
            x = layer(x)
        return self.head(x[:, -1])


def test_find_layer_list():
    m = Tiny()
    parent, attr, layers = find_layer_list(m)
    assert parent is m and attr == "layers" and len(layers) == 6


@cuda
@pytest.mark.parametrize("resident,n_slots", [(0, 2), (2, 2), (0, 1), (0, 3)])
def test_stream_matches_gpu(resident, n_slots):
    torch.manual_seed(0)
    ref = Tiny().to(torch.bfloat16)
    ids = torch.randint(0, 100, (5, 17))
    gpu = copy.deepcopy(ref).cuda()
    with torch.no_grad():
        want = gpu(ids.cuda()).float()
    m = stream_model(copy.deepcopy(ref), "cuda", resident_layers=resident, n_slots=n_slots)
    with torch.no_grad():
        for _ in range(3):  # repeated calls reuse slots correctly
            got = m(ids.cuda()).float()
            assert torch.equal(got, want)
    st = m.estafet.stats()
    assert st.layers_streamed == 6 - resident
    # streamed weights are back in pinned CPU memory between calls
    for i in range(resident, 6):
        assert all(p.device.type == "cpu" and p.is_pinned() for p in m.layers[i].parameters())


@cuda
def test_grad_mode_rejected():
    m = stream_model(Tiny().to(torch.bfloat16), "cuda")
    with pytest.raises(RuntimeError, match="inference only"):
        m(torch.randint(0, 100, (1, 4)).cuda())


@cuda
@pytest.mark.parametrize("resident,n_slots", [(0, 2), (2, 2), (0, 1)])
def test_int8_close_and_smaller(resident, n_slots):
    torch.manual_seed(0)
    ref = Tiny(d=128, n=6).to(torch.bfloat16)
    ids = torch.randint(0, 100, (5, 17))
    gpu = copy.deepcopy(ref).cuda()
    with torch.no_grad():
        want = gpu(ids.cuda()).float()
    m = stream_model(copy.deepcopy(ref), "cuda", resident_layers=resident, n_slots=n_slots, quant="int8")
    with torch.no_grad():
        for _ in range(2):  # repeated calls reuse slots and scratch correctly
            got = m(ids.cuda()).float()
    # int8 per-row quantization: close to the bf16 reference, not exact
    assert (got - want).abs().max() < 0.5 * want.abs().max() + 1e-3
    assert torch.corrcoef(torch.stack([got.flatten(), want.flatten()]))[0, 1] > 0.99
    st = m.estafet.stats()
    assert st.quant == "int8"
    bf16 = stream_model(copy.deepcopy(ref), "cuda", resident_layers=resident, n_slots=n_slots).estafet.stats()
    assert st.cpu_bytes < 0.65 * bf16.cpu_bytes  # roughly half the RAM and PCIe traffic per layer


@cuda
def test_auto_resident():
    m = stream_model(Tiny().to(torch.bfloat16), "cuda", resident_layers="auto", reserve_gb=0.5)
    assert m.estafet.stats().layers_resident == 6 - 2  # everything fits except the two slots
