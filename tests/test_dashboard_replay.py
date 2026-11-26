"""Replay report permissions, native round-trip, and hidden-information regressions."""

import json
from pathlib import Path

import pytest

from jieqi_rl.game import Game, action_code
from scripts.dashboard_replay import ReplayInvalid, ReplayNotFound, ReplayStore


REPORT_PATH = "runs/selected/arena.json"


def game_record(**changes):
    record = {
        "deal": 516, "a_color": 1, "score": None, "reason": "ply_limit", "fault_player": None,
        "moves": [action_code("b2b9")],
        "terminal_board": None, "detail": "do not export raw evaluator stderr",
    }
    return record | changes


def make_report(repo, games, path=REPORT_PATH):
    output = repo / path
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        "players": {"a": "sample:challenger.pt", "b": "uci:opponent.json"},
        "games": games,
    }), encoding="utf-8")
    return output


def test_scope_requires_explicit_report_or_selected_directory(tmp_path):
    selected = make_report(tmp_path, [game_record()])
    unselected = make_report(tmp_path, [game_record()], "runs/sibling/arena.json")
    nested = make_report(tmp_path, [game_record()], "runs/selected/nested/arena.json")
    store = ReplayStore(tmp_path, [selected.parent])
    assert store.games(REPORT_PATH)["games"][0]["plies"] == 1
    for disallowed in (
        str(selected), "runs/selected/../sibling/arena.json",
        r"runs\selected\arena.json", "runs/selected/arena.json:stream",
        unselected.relative_to(tmp_path).as_posix(), nested.relative_to(tmp_path).as_posix(), "runs/selected/missing.json",
    ):
        with pytest.raises(ReplayNotFound):
            store.games(disallowed)
    with pytest.raises(ValueError):
        ReplayStore(tmp_path, [tmp_path / "runs"])
    assert ReplayStore(tmp_path, [selected]).games(REPORT_PATH)["report_path"] == REPORT_PATH


def test_capture_is_private_in_both_player_replay_modes(tmp_path, monkeypatch):
    make_report(tmp_path, [game_record()])
    store = ReplayStore(tmp_path, [Path("runs/selected")])
    monkeypatch.setattr(Game, "truth", property(lambda _: pytest.fail("player replay read referee truth")))
    assembled = store.games(REPORT_PATH)
    assert assembled["games"] == [{
        "game": 0, "a_color": 1, "plies": 1, "score": None, "reason": "ply_limit", "fault_player": None,
    }]
    assert assembled["players"] == {"a": "sample:challenger.pt", "b": "uci:opponent.json"}

    victim = store.replay(REPORT_PATH, 0)
    capturer = store.replay(REPORT_PATH, 0, "b")
    assert victim["perspective"] == "a" and victim["viewer"] == 1
    assert capturer["perspective"] == "b" and capturer["viewer"] == 0
    assert not {"deal", "detail", "terminal_board"}.intersection(victim)
    assert not {"deal", "detail", "terminal_board"}.intersection(capturer)
    assert victim["frames"][0] == capturer["frames"][0]
    assert victim["frames"][0]["board"].count("X") == 15
    assert victim["frames"][0]["board"].count("x") == 15
    assert victim["frames"][0]["last_move"] is None
    public = victim["frames"][1]
    private = capturer["frames"][1]
    assert public["board"] == private["board"]
    assert public["ply"] == 1 and public["turn"] == 1
    assert public["last_move"] == {
        "action": action_code("b2b9"), "origin": 19, "destination": 82, "actor": 0,
        "captured": True, "captured_was_hidden": True, "captured_identity": None, "revealed_mover": "N",
    }
    assert private["last_move"]["captured_identity"] == "P"
    assert public["captures"]["red"] == [{"identity": None, "was_hidden": True}]
    assert private["captures"]["red"] == [{"identity": "P", "was_hidden": True}]


def test_explicit_omniscience_reveals_hidden_pieces_and_serializes_big_deal(tmp_path):
    make_report(tmp_path, [game_record(), game_record(deal=2**64 - 1, moves=[])])
    store = ReplayStore(tmp_path, [Path("runs/selected")])
    truth = store.replay(REPORT_PATH, 0, "truth")
    assert truth["viewer"] is None and truth["deal"] == "516"
    assert all(code not in truth["frames"][0]["board"] for code in "Xx")
    assert len(truth["frames"][0]["dark_squares"]) == 30
    assert truth["frames"][1]["last_move"]["captured_identity"] == "P"
    maximum = store.replay(REPORT_PATH, 1, "truth")
    assert maximum["deal"] == "18446744073709551615"


@pytest.mark.parametrize("moves,score,reason,error", [
    ([8100], None, "ply_limit", "illegal at ply 1"),
    ([action_code("b2b9"), action_code("b2b9")], None, "ply_limit", "illegal at ply 2"),
    ([], 1, "terminal", "result disagrees"),
    ([], None, "terminal", "result disagrees"),
])
def test_replay_rejects_illegal_input_or_unverified_result(tmp_path, moves, score, reason, error):
    make_report(tmp_path, [game_record(moves=moves, score=score, reason=reason)])
    store = ReplayStore(tmp_path, [Path("runs/selected")])
    with pytest.raises(ReplayInvalid, match=error):
        store.replay(REPORT_PATH, 0)


def test_replay_reconstructs_real_completed_arena_games(tmp_path):
    from jieqi_rl.evaluation import Competitor, Settings, evaluate

    settings = Settings(pairs=1, seed=17)
    report = evaluate(Competitor("random", settings), Competitor("random", settings), settings)
    make_report(tmp_path, report["games"])
    store = ReplayStore(tmp_path, [Path("runs/selected")])
    for index, original in enumerate(report["games"]):
        replay = store.replay(REPORT_PATH, index)
        assert replay["score"] == original["score"]
        last = replay["frames"][-1]
        assert last["ply"] == len(original["moves"])
        assert last["outcome"] * (1 if replay["a_color"] == 0 else -1) == 2 * original["score"] - 1
        assert last["no_capture_plies"] == original["terminal_board"]["no_capture_plies"]
        assert last["position_occurrences"] == original["terminal_board"]["position_occurrences"]
    with pytest.raises(ReplayNotFound):
        store.replay(REPORT_PATH, 2)
    with pytest.raises(ReplayInvalid):
        store.replay(REPORT_PATH, 0, "neither")
