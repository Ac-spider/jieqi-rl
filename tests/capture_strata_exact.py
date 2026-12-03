"""Exact finite-pool comparisons of root capture samplers. Run with Python; no model required."""

from fractions import Fraction
from itertools import permutations
from math import prod
from statistics import mean, pvariance


# Native identity order: rook, horse, elephant, advisor, cannon, soldier.
PIECES = "RRNNBBAACCPPPPP"
SIZE = len(PIECES)


def systematic_means(values, blocks):
    """One random initial rank, with evenly spaced shifts shared across worlds."""
    return [
        mean(values[(start + j * SIZE // blocks) % SIZE] for j in range(blocks))
        for start in range(SIZE)
    ]


def stratum_means(values, blocks):
    """Enumerate the integer jitter used by the native one-focal sampler."""
    return [
        mean(values[(j * SIZE + ticket) // blocks] for ticket in range(SIZE))
        for j in range(blocks)
    ]


def two_victims(blocks):
    # The score is one when two distinct enemy dark pieces have the same kind.
    # Given A's kind, B is uniform among the 14 remaining physical pieces.
    conditional = [Fraction(PIECES.count(kind) - 1, SIZE - 1) for kind in PIECES]
    p = mean(conditional)
    iid = p * (1 - p) / blocks
    # The two-target prototype rotates both sampled ranks together. Its relative
    # rank stays fixed between worlds. Shuffling visit order leaves the mean intact.
    shifts = [j * SIZE // blocks for j in range(blocks)]
    joint = pvariance([
        Fraction(sum(PIECES[(a + s) % SIZE] == PIECES[(b + s) % SIZE] for s in shifts), blocks)
        for a, b in permutations(range(SIZE), 2)
    ])
    # With only A stratified and fresh conditional worlds, each stratum gives
    # an independent Bernoulli observation with its own success probability.
    qs = stratum_means(conditional, blocks)
    jitter = sum(q * (1 - q) for q in qs) / blocks**2
    assert p == Fraction(1, 7) and jitter < iid < joint
    print(f"same kind, {blocks} worlds: mean={p}, variance "
          f"iid={float(iid):.8f}, joint rotation={float(joint):.8f}, "
          f"one focal with independent jitter={float(jitter):.8f}")


def capture_vs_quiet():
    # Capture pays one for a rook, elephant, or cannon; a quiet move always
    # pays 0.1. With four visits, the quiet move wins iff all captures pay zero.
    blocks = 4
    payoff = [Fraction(kind in "RBC") for kind in PIECES]
    p = mean(payoff)
    systematic = systematic_means(payoff, blocks)
    qs = stratum_means(payoff, blocks)
    variances = [p * (1 - p) / blocks, pvariance(systematic), sum(q * (1 - q) for q in qs) / blocks**2]
    misses = [(1 - p)**blocks, Fraction(systematic.count(0), SIZE), prod(1 - q for q in qs)]
    assert p == Fraction(2, 5)
    assert variances == [Fraction(3, 50), Fraction(8, 75), Fraction(7, 150)]
    assert misses == [Fraction(81, 625), Fraction(1, 3), Fraction(343, 3375)]
    print(f"capture vs quiet, {blocks} worlds: true capture={p}, true quiet=1/10")
    for name, var, miss in zip(("iid", "one focal with rotation", "one focal with independent jitter"),
                               variances, misses):
        print(f"  {name}: variance={float(var):.8f}, worse move chosen={float(miss):.6%}")


def close_decision():
    # For a tighter decision threshold lower variance can still increase wrong
    # moves. A capture pays one for a rook/horse. Quiet pays 0.26, narrowly
    # below 4/15. Four samples need at least two hits to select the capture.
    payoff = [Fraction(kind in "RN") for kind in PIECES]
    p = mean(payoff)
    qs = stratum_means(payoff, 4)
    assert qs == [1, Fraction(1, 15), 0, 0]
    iid_miss = (1 - p)**4 + 4 * p * (1 - p)**3
    jitter_miss = 1 - qs[1]
    print(f"near tie, true capture={p}, true quiet=0.26: worse move chosen "
          f"iid={float(iid_miss):.6%}, one focal with independent jitter={float(jitter_miss):.6%}")


if __name__ == "__main__":
    for stage in (4, 8):
        two_victims(stage)
    capture_vs_quiet()
    close_decision()
