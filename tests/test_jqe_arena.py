import random
from dataclasses import asdict

import pytest
import torch

from jieqi_rl import jqe_arena, jqe_data
from jieqi_rl.model import ModelConfig, PolicyValueNet


class _RandomEngine:
    def __init__(self, *_):
        self.rng = random.Random(0)
        self.colors = set()

    def new_game(self):
        self.colors = set()

    def search(self, observation, nodes):
        self.colors.add(observation.turn)
        assert observation.viewer == observation.turn and len(self.colors) == 1  # one colour per game
        return jqe_data.SearchLabel(self.rng.choice(observation.legal_actions), 0, 0, 1)

    def close(self):
        pass


@pytest.mark.parametrize("mode", ["direct", "gumbel", "fast"])
def test_paired_matches_complete(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(jqe_arena, "Jqe", _RandomEngine)
    torch.manual_seed(0)
    config = ModelConfig.small()
    path = tmp_path / "net.pt"
    torch.save(dict(model=PolicyValueNet(config).state_dict(), model_config=asdict(config)), path)
    args = jqe_arena.parse_args(["--checkpoint", str(path), "--mode", mode, "--simulations", "4", "--candidates", "2",
                                 "--jqe-binary", "jqe", "--jqe-net", "net", "--pairs", "3", "--concurrency", "4",
                                 "--max-plies", "60", "--device", "cpu", "--out", str(tmp_path / "r.jsonl")])
    report = jqe_arena.run(args)
    assert report["games"] == 6 and report["pairs"] == 3
    assert report["wins"] + report["draws"] + report["losses"] == 6
    assert 0 <= report["score"] <= 1
