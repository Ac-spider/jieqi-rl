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
