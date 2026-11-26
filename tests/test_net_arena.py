from dataclasses import asdict

import pytest
import torch

from jieqi_rl import net_arena
from jieqi_rl.model import ModelConfig, PolicyValueNet


@pytest.mark.parametrize("mode", ["direct", "fast"])
def test_two_checkpoints_play_paired_deals(tmp_path, mode):
    config = ModelConfig.small()
    paths = []
    for seed in (0, 1):
        torch.manual_seed(seed)
        path = tmp_path / f"net{seed}.pt"
        torch.save(dict(model=PolicyValueNet(config).state_dict(), model_config=asdict(config)), path)
        paths.append(path)
    args = net_arena.parse_args(["--a", str(paths[0]), "--b", str(paths[1]), "--mode", mode, "--simulations", "4",
                                 "--candidates", "2", "--pairs", "3", "--max-plies", "40", "--device", "cpu",
                                 "--out", str(tmp_path / "r.jsonl")])
    report = net_arena.run(args)
    assert report["games"] == 6 and report["pairs"] == 3
    assert report["wins"] + report["draws"] + report["losses"] == 6
    assert report["a"] == str(paths[0]) and "jqe_nodes" not in report


def test_hybrid_takes_policy_and_value_from_different_checkpoints(tmp_path):
    config = ModelConfig.small()
    nets = []
    for seed in (0, 1):
        torch.manual_seed(seed)
        nets.append(PolicyValueNet(config).eval())
    hybrid = net_arena.HybridNet(*nets).eval()
    from jieqi_rl.game import Game
    from jieqi_rl.model import encode_batch
    with Game(5) as game:
        batch = encode_batch([game.observe()])
    with torch.no_grad():
        logits, shaped, outcome = hybrid(batch, include_outcome=True, packed_policy=True)
        assert torch.equal(logits, nets[0](batch, packed_policy=True)[0])
        assert torch.equal(outcome, nets[1](batch, include_outcome=True, value_only=True))
        assert torch.equal(shaped, nets[1](batch, value_only=True))
