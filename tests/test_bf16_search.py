from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch

from jieqi_rl.game import Game
from jieqi_rl.jqe_arena import load_model
from jieqi_rl.model import ModelConfig, PolicyValueNet, encode_batch
from jieqi_rl.selfplay import _load_checkpoint, _predict, actor_digest


@pytest.mark.parametrize("device_type", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.cuda is None or int(torch.version.cuda.split(".")[0]) < 11
    or torch.cuda.get_device_capability()[0] < 8,
    reason="needs BF16 CUDA"))])
def test_search_replicas_match_original_checkpoint_and_leave_fp32_loader_available(tmp_path, device_type):
    device = torch.device(device_type)
    model = PolicyValueNet(ModelConfig.small())
    torch.nn.init.normal_(model.outcome[-1].weight, std=0.1)
    checkpoint = dict(model=model.state_dict(), model_config=asdict(model.config), step=91)
    path = tmp_path / "actor.pt"
    torch.save(checkpoint, path)
    fp32 = load_model(path, device)
    arena = load_model(path, device, bf16_search=True)
    actor = _load_checkpoint(path, device, None)
    assert actor.actor_id == actor_digest(checkpoint["model"], checkpoint["model_config"])
    assert fp32.origins.weight.dtype == torch.float32
    with Game(42) as game, torch.inference_mode():
        opening = game.observe()
        game.step(opening.legal_actions[0])
        batch = encode_batch([opening, game.observe()], device)
        fp32(batch, include_outcome=True, packed_policy=True)  # default loader permits full-precision inference
        expected = _predict(fp32, batch)
        for replica in (arena, actor.model):
            assert replica.origins.weight.dtype == (torch.bfloat16 if device_type == "cuda" else torch.float32)
            assert replica.piece_embedding.weight.dtype == torch.float32
            assert replica.output_norm.weight.dtype == torch.float32
            torch.testing.assert_close(_predict(replica, batch), expected, rtol=0, atol=0)


@pytest.mark.parametrize("cuda,major,expected", [
    (None, 9, torch.float32), ("10.2", 8, torch.float32), ("12.1", 7, torch.float32), ("12.1", 8, torch.bfloat16),
])
def test_precast_checks_native_support_on_replica_device(monkeypatch, cuda, major, expected):
    model = PolicyValueNet(ModelConfig.small()).eval()
    device = torch.device("cuda:1")
    model.piece_embedding = torch.nn.Module()
    model.piece_embedding.weight = SimpleNamespace(device=device)

    def capability(selected):
        assert selected == device
        return major, 0

    monkeypatch.setattr(torch.version, "cuda", cuda)
    monkeypatch.setattr(torch.cuda, "get_device_capability", capability)
    # PyTorch 2.3 accepts no keyword and may return True for software emulation.
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    model.prepare_bf16_search()
    assert model.origins.weight.dtype == expected
