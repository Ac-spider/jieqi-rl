from dataclasses import asdict

import pytest
import torch

from jieqi_rl.model import ModelConfig, PolicyValueNet
from scripts.play_server import ModelLibrary, PlayService


@pytest.fixture
def service(tmp_path):
    config = ModelConfig.small()
    torch.save(dict(model=PolicyValueNet(config).state_dict(), model_config=asdict(config), step=7),
               tmp_path / "tiny.pt")
    return PlayService(ModelLibrary([tmp_path], torch.device("cpu")))


@pytest.mark.parametrize("mode", ["direct", "sample", "fast"])
@pytest.mark.parametrize("human", [0, 1])
def test_human_and_network_alternate_until_undo(service, mode, human):
    model = service.library.listing()[0]["id"]
    state = service.new(dict(model=model, mode=mode, simulations=8, human=human, deal=12345))
    assert state["model_info"]["step"] == 7 and state["truth"] is None
    token = state["id"]
    for _ in range(6):
        if state["turn"] == human:
            assert state["legal"]
            state = service.human_move(token, state["legal"][0])
        else:
            assert state["legal"] == []
            state = service.ai_move(token)
        if state["finished"]:
            break
    plies = len(state["moves"])
    assert all(move["eval"] is not None for move in state["moves"] if move["actor"] != human)
    state = service.undo(token)
    assert state["turn"] == human and len(state["moves"]) < plies and not state["finished"]


def test_rejects_illegal_and_out_of_turn_moves(service):
    model = service.library.listing()[0]["id"]
    state = service.new(dict(model=model, mode="direct", human=1, deal=1))
    with pytest.raises(ValueError):
        service.human_move(state["id"], 0)  # red is to move, the human plays black
    state = service.ai_move(state["id"])
    with pytest.raises(ValueError):
        service.human_move(state["id"], 0)


def test_hidden_layout_is_shown_only_after_the_game(service):
    model = service.library.listing()[0]["id"]
    state = service.new(dict(model=model, mode="direct", human=0, deal=5))
    assert state["truth"] is None and "X" in state["board"]
    state = service.resign(state["id"])
    assert state["finished"] and state["score"] == 0.0 and "X" not in state["truth"]


@pytest.mark.parametrize("human", [0, 1])
def test_real_game_rebuilds_exactly_the_users_view(service, human):
    """Transcribe a game whose layout the server never sees; its view must match the user's real one."""
    import random

    from jieqi_rl.game import Game

    model = service.library.listing()[0]["id"]
    state = service.new(dict(model=model, kind="real", mode="direct", human=human))
    token = state["id"]
    rng = random.Random(human)
    with Game(9876 + human) as real:
        for ply in range(120):
            if real.outcome is not None:
                break
            if real.turn == human and ply % 3 == 0:
                state = service.suggest(token)
                assert state["suggestion"]["action"] in real.observe().legal_actions
            action = rng.choice(real.observe().legal_actions)
            real.step(action)
            event = real.observe(human).history[-1]
            reveal = event.revealed_mover.value if event.revealed_mover else None
            captured = event.captured_identity.value if event.captured_was_hidden and event.captured_identity else None
            state = service.enter(token, action, reveal, captured)
            mine = service.sessions[token].game.observe(human)
            assert mine == real.observe(human)
            assert mine.packed_history == real.observe(human).packed_history
        assert state["truth"] is None
        before = len(state["moves"])
        state = service.undo(token)
        assert len(state["moves"]) == before - 1


def test_real_game_requires_and_checks_reported_identities(service):
    model = service.library.listing()[0]["id"]
    state = service.new(dict(model=model, kind="real", mode="direct", human=0))
    token = state["id"]
    dark_move = next(a for a in state["legal"] if state["board"][a // 90] == "X")
    with pytest.raises(ValueError):
        service.enter(token, dark_move)  # a dark piece moved without saying what it turned out to be
    with pytest.raises(ValueError):
        service.enter(token, dark_move, "K")
    state = service.enter(token, dark_move, "R")
    assert state["pools"]["red"]["R"] == 1 and state["turn"] == 1
