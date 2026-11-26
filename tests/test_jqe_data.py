import random
import sys
import textwrap

import numpy as np
import pytest

from jieqi_rl import jqe_data
from jieqi_rl.game import Game, action_code
from jieqi_rl.model import encode_observation


def test_info_lines_give_depth_score_and_bound():
    line = "info depth 8 seldepth 11 multipv 1 score cp -95 nodes 18366 nps 1 hashfull 5 time 6 pv a3a4"
    assert jqe_data.parse_info(line) == (8, -95, 0)
    assert jqe_data.parse_info("info depth 9 seldepth 9 multipv 1 score cp 40 lowerbound nodes 9") == (9, 40, 1)
    assert jqe_data.parse_info("info depth 9 seldepth 9 multipv 1 score cp 40 upperbound nodes 9") == (9, 40, -1)
    # Mate in 2 moves is 3 plies; being mated in 2 moves is 4 plies.
    assert jqe_data.parse_info("info depth 5 seldepth 3 multipv 1 score mate 2 nodes 1") == (5, 32000 - 3, 0)
    assert jqe_data.parse_info("info depth 5 seldepth 4 multipv 1 score mate -2 nodes 1") == (5, -32000 + 4, 0)
    assert jqe_data.parse_info("info string EvalFile loaded x") is None


_STUB = textwrap.dedent("""
    import sys
    for line in sys.stdin:
        line = line.strip()
        if line == "uci":
            print("id name stub"); print("uciok")
        elif line.startswith("setoption name EvalFile value "):
            print("info string EvalFile loaded " + line.rsplit(" ", 1)[1])
        elif line == "isready":
            print("readyok")
        elif line.startswith("go nodes") and sys.argv[1:] == ["silent"]:
            print("bestmove h2e2")
        elif line.startswith("go nodes"):
            print("info depth 3 seldepth 4 multipv 1 score cp 12 nodes 10 pv h2e2")
            print("info depth 4 seldepth 6 multipv 1 score cp 40 lowerbound nodes 30 pv h2e2")
            print("bestmove h2e2")
        elif line == "quit":
            break
        sys.stdout.flush()
""")


@pytest.mark.parametrize("mode, expected", [((), (12, 0, 3)), (("silent",), (0, jqe_data.NO_SCORE, 0))])
def test_engine_reports_the_last_exact_iteration(tmp_path, mode, expected):
    stub = tmp_path / "stub.py"
    stub.write_text(_STUB, encoding="utf-8")
    # A silent search ran out of nodes inside its first iteration: a move but no score.
    engine = jqe_data.Jqe([sys.executable, str(stub), *mode], "net.jqn", 16)
    try:
        engine.new_game()
        with Game(3) as game:
            label = engine.search(game.observe(), 5000)
    finally:
        engine.close()
    assert label == jqe_data.SearchLabel(action_code("h2e2"), *expected)


class _RandomEngine:
    def __init__(self, seed):
        self.rng = random.Random(seed)

    def new_game(self):
        pass

    def search(self, observation, nodes):
        return jqe_data.SearchLabel(self.rng.choice(observation.legal_actions), len(observation.history), 0, 1)

    def close(self):
        pass


def test_shards_replay_to_the_same_encoded_positions(tmp_path):
    engines = [_RandomEngine(1), _RandomEngine(2)]
    games = [jqe_data.play_game(seed, engines, nodes=10, opening=3, max_plies=40) for seed in (11, 12)]
    path = tmp_path / "shard-000000.npz"
    assert jqe_data.write_shard(path, games, {"nodes": 10}) == sum(len(game.positions) for game in games)
    arrays, meta = jqe_data.load_shard(path)
    assert (meta["nodes"], meta["format"]) == (10, jqe_data.FORMAT)
    for index, game in enumerate(games):
        first, last = arrays["game_action_offsets"][index:index + 2]
        actions = arrays["game_actions"][first:last].tolist()
        assert actions == game.actions
        assert bool(arrays["game_capped"][index]) == game.capped == (game.outcome == 0 and len(actions) == 40)
        rows = np.flatnonzero(arrays["game"] == index)
        # Labels start after the random opening and cover every later ply.
        assert arrays["ply"][rows].tolist() == list(range(3, len(actions)))
        with Game(int(arrays["game_seed"][index])) as replay:
            for ply, action in enumerate(actions):
                if ply >= 3:
                    row = rows[ply - 3]
                    stored, fresh = jqe_data.observation_at(arrays, row), encode_observation(replay.observe())
                    assert np.array_equal(stored.board, fresh.board)
                    assert np.array_equal(stored.global_features, fresh.global_features)
                    assert np.array_equal(stored.history, fresh.history)
                    assert np.array_equal(stored.legal_actions, fresh.legal_actions)
                    assert stored.black_to_move == fresh.black_to_move == bool(replay.turn)
                    assert arrays["move"][row] == action and action in stored.legal_actions.tolist()
                    assert arrays["score"][row] == len(replay.observe().history)
                    sign = -1 if stored.black_to_move else 1
                    assert arrays["result"][row] == sign * arrays["game_outcome"][index]
                replay.step(action)


def test_workers_resume_after_the_last_complete_shard(tmp_path):
    settings = jqe_data.Settings(str(tmp_path), "jqe", "net", nodes=10, games_per_shard=1, shards=1,
                                 random_plies=2, max_plies=12)
    jqe_data.run_worker(4, settings, lambda: _RandomEngine(0))
    first = tmp_path / "worker-004" / "shard-000000.npz"
    stamp = first.stat().st_mtime_ns
    jqe_data.run_worker(4, jqe_data.Settings(**{**settings.__dict__, "shards": 2}), lambda: _RandomEngine(0))
    assert sorted(path.name for path in first.parent.iterdir()) == ["shard-000000.npz", "shard-000001.npz"]
    assert first.stat().st_mtime_ns == stamp
    one, _ = jqe_data.load_shard(first)
    two, _ = jqe_data.load_shard(first.parent / "shard-000001.npz")
    assert one["game_seed"][0] != two["game_seed"][0]


def test_settings_reject_nonpositive_budgets():
    with pytest.raises(SystemExit):
        jqe_data.main(["--out", "x", "--binary", "b", "--net", "n", "--nodes", "0"])
