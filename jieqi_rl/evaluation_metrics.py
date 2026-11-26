"""Diagnostics derived from saved evaluation games using only the standard library."""

from collections import Counter
from collections.abc import Mapping, Sequence
import math


def percentile(values: Sequence[float], probability: float) -> float:
    if not values:
        raise ValueError("cannot take the percentile of empty data")
    ordered = sorted(values)
    index = (len(ordered) - 1) * probability
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (index - lower) * (ordered[upper] - ordered[lower])


def summarize_game_diagnostics(games: Sequence[Mapping]) -> dict:
    """Summarize completed games and expose coverage for optional terminal observations.

    The terminal counters describe endpoints rather than the reason adjudication fired.
    Both boundaries can be true for one draw. A missing legacy observation contributes
    to the outcome count only, except that its separately persisted moves provide length.
    """
    lengths = []
    material = {"wins": [], "draws": [], "losses": []}
    results = {1: "wins", 0.5: "draws", 0: "losses"}
    completed_games = draws = board_known = drawn_board_known = 0
    no_capture_draws = repeated_position_draws = both_boundaries = 0
    for game in games:
        if not isinstance(game, Mapping):
            continue
        score = game.get("score")
        if type(score) not in (int, float) or score not in results:
            continue
        completed_games += 1
        is_draw = score == 0.5
        draws += is_draw
        moves = game.get("moves")
        if isinstance(moves, list):
            lengths.append(len(moves))
        terminal = game.get("terminal_board")
        if not isinstance(terminal, Mapping):
            continue

        lead = terminal.get("material_lead_a")
        if type(lead) in (int, float) and math.isfinite(lead):
            material[results[score]].append(lead)
        no_capture, occurrences = terminal.get("no_capture_plies"), terminal.get("position_occurrences")
        if type(no_capture) is not int or no_capture < 0 or type(occurrences) is not int or occurrences < 1:
            continue
        board_known += 1
        if is_draw:
            drawn_board_known += 1
            no_capture_draws += no_capture >= 80
            repeated_position_draws += occurrences >= 3
            both_boundaries += no_capture >= 80 and occurrences >= 3

    # With zero draws and at least one completed game, every draw count is known to be zero.
    observed_draw_boundaries = drawn_board_known > 0 or (completed_games > 0 and draws == 0)
    return {
        "completed_games": completed_games,
        "plies_known_games": len(lengths),
        "mean_game_plies": sum(lengths) / len(lengths) if lengths else None,
        "p50_game_plies": percentile(lengths, 0.50) if lengths else None,
        "p95_game_plies": percentile(lengths, 0.95) if lengths else None,
        "p99_game_plies": percentile(lengths, 0.99) if lengths else None,
        "game_plies_histogram": [list(item) for item in sorted(Counter(lengths).items())],
        "terminal_board_known_games": board_known,
        "draws_with_known_terminal_board": drawn_board_known,
        "draw_at_no_capture_limit": no_capture_draws if observed_draw_boundaries else None,
        "draw_at_repeated_position": repeated_position_draws if observed_draw_boundaries else None,
        "draw_at_both_boundaries": both_boundaries if observed_draw_boundaries else None,
        "material_lead_a_by_result": {
            outcome: {"known_games": len(values), "mean": sum(values) / len(values) if values else None}
            for outcome, values in material.items()
        },
    }
