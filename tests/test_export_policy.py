import io

import torch

from scripts.export_policy import export_policy


def test_policy_export_keeps_weights_but_excludes_optimizer_state(tmp_path):
    source = tmp_path / "training.pt"
    weights = {"head.weight": torch.tensor([0.5, -0.25])}
    config = {"width": 32}
    torch.save({"model": weights, "model_config": config, "optimizer": {"slots": torch.ones(3)},
                "iteration": 4}, source)
    buffer = io.BytesIO()
    export_policy(source, buffer)
    buffer.seek(0)
    result = torch.load(buffer, weights_only=True)
    assert set(result) == {"model", "model_config", "iteration"}
    assert result["model_config"] == config and result["iteration"] == 4
    torch.testing.assert_close(result["model"]["head.weight"], weights["head.weight"])
