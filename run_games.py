"""
Mancala tournament runner / CLI.

Runs 100-style tournaments of random(P1) vs alphabeta(P2) at a chosen
search depth, using the v2-optimized parallel pipeline (multiprocessing
across games, per-worker opening-book cache, three-stage preseed BFS,
LPT scheduling). This is the only execution path -- there is no serial
fallback and no alternate mode.

Usage:
    python3 run_games.py --depth N --games N [--seed N]

Examples:
    python3 run_games.py --depth 10 --games 100
    python3 run_games.py --depth 10 --games 100 --seed 42

Module layout (top to bottom):

    1. CLI (argparse parser + validation).
    2. Single-game core (`_play_tournament_game`): one cached game loop
       used by both the parallel workers and the small-batch serial
       path.
    3. Preseed BFS (`_build_preseed` and its helpers): three-stage BFS
       from the opening board. Each stage enumerates AI-on-move
       positions reachable after one more ply of P1 random play, then
       fans them out across the pool so each board costs ~one alphabeta
       in wall time instead of one per worker. The resulting dict is
       shared with every worker as its initial cache.
    4. LPT scheduling (`_lpt_order`): longest-processing-time-first.
       Seeds sorted by empirical turn-count estimate so workers see
       long games first and pack short ones into the tail.
    5. Pool lifecycle (`_get_pool`, `_shutdown_pool`): one persistent
       pool per worker-count, rebuilt on mismatch, torn down at
       interpreter exit.
    6. Public entry points (`run_tournament`, `main`).

Tightened-benchmark rule (see .evo/project.md): any work that speeds up
`run_tournament` must happen inside its call chain. The pool is
lazy-initialized and the preseed runs per call; nothing at import time
does game computation.
"""

import argparse
import atexit
import multiprocessing as mp
import os
import random
import time

from logic import (
    initial_board,
    apply_move,
    is_game_over,
    get_valid_moves,
    final_score,
)
from players import alphabeta_player


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser():
    """Return the argparse parser for the CLI."""
    parser = argparse.ArgumentParser(
        prog="run_games.py",
        description="Run a parallel random-vs-alphabeta Mancala tournament.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--depth", required=True, type=int,
                        help="Alphabeta search depth (plies).")
    parser.add_argument("--games", required=True, type=int,
                        help="Number of games to play.")
    parser.add_argument("--seed", type=int, default=1,
                        help="First RNG seed; games use "
                             "[seed, seed+1, ..., seed+games-1].")
    return parser


def validate_args(args, parser):
    """Enforce value constraints argparse can't express directly."""
    if args.depth < 1:
        parser.error("--depth must be >= 1")
    if args.games < 1:
        parser.error("--games must be >= 1")


# ---------------------------------------------------------------------------
# Single-game core
# ---------------------------------------------------------------------------

def _play_tournament_game(depth, seed, cache):
    """Play one random-vs-alphabeta game and return its per-game record.

    Args:
      depth: alphabeta search depth.
      seed:  RNG seed for P1's random moves.
      cache: (board, player, depth) -> move dict. Read before each AI
             move; missing keys are filled by running a real alphabeta
             search. Caller owns the dict's lifetime (fresh per-call in
             the serial path, per-worker in the parallel path).

    Returns:
      (winner, p1_score, p2_score, turns)
      winner: 0 for a tie, 1 if P1 won, 2 if P2 won.
    """
    rng = random.Random(seed)
    board = initial_board()
    player = 1
    turns = 0

    while not is_game_over(board):
        if player == 1:
            pit = rng.choice(get_valid_moves(board, player))
        else:
            key = (board, player, depth)
            cached = cache.get(key)
            if cached is None:
                pit = alphabeta_player(board, player, depth)
                cache[key] = pit
            else:
                pit = cached
        board, player = apply_move(board, player, pit)
        turns += 1

    p1, p2 = final_score(board)
    winner = 1 if p1 > p2 else 2 if p2 > p1 else 0
    return winner, p1, p2, turns


# Per-worker opening-book cache. Populated from the preseed on the
# first call of each `run_tournament` epoch, then grown lazily by
# `_play_tournament_game` as games visit new positions. Lives in the
# module globals of each forked worker process; the main process never
# touches these (small-batch path uses a fresh local cache).
_WORKER_CACHE = {}
_WORKER_EPOCH = None


def _worker_play_game(depth, seed, epoch, preseed):
    """Parallel-pool entry point. Flat positional args so `pool.starmap`
    can dispatch without the caller packing tuples.

    `epoch` is a monotonic token bumped by each `run_tournament` call;
    when it changes we reset the worker-local cache from the caller's
    preseed so each call re-measures honestly.
    """
    global _WORKER_CACHE, _WORKER_EPOCH
    if epoch != _WORKER_EPOCH:
        _WORKER_CACHE = dict(preseed)
        _WORKER_EPOCH = epoch
    return _play_tournament_game(depth, seed, _WORKER_CACHE)


def _preseed_one(board, player, depth):
    """Compute a single alphabeta response. Pool entry point for the
    preseed stages; each call pays one real search so the total wall
    time for N boards is ~N / n_workers alphabeta calls.

    Returns a (key, move) pair so the caller can fold the results
    straight into the preseed dict via `dict.update(pool.starmap(...))`.
    """
    return (board, player, depth), alphabeta_player(board, player, depth)


# ---------------------------------------------------------------------------
# Preseed: BFS over early-game AI-on-move positions
# ---------------------------------------------------------------------------

def _ai_on_move_after_p1(board):
    """From a P1-on-move `board`, return every reachable board that is
    AI-on-move (skipping game-over boards; they need no preseed entry).
    Handles P1 mancala-landing extra turns by fanning out across the
    subsequent P1 random choices until the turn passes to P2.
    """
    out = []
    seen = set()
    stack = [board]
    while stack:
        b = stack.pop()
        if is_game_over(b):
            continue
        for pit in get_valid_moves(b, 1):
            nb, nplayer = apply_move(b, 1, pit)
            if is_game_over(nb):
                continue
            if nplayer == 1:
                # P1 earned another turn; keep fanning out.
                if nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
            else:
                out.append(nb)
    return out


def _initial_preseed_keys(depth):
    """Deduplicated preseed keys for the ply-0 fan-out from the opening
    board. A "key" is `(board, 2, depth)`, matching the cache format."""
    seen = set()
    keys = []
    for board in _ai_on_move_after_p1(initial_board()):
        key = (board, 2, depth)
        if key not in seen:
            seen.add(key)
            keys.append(key)
    return keys


def _advance_ai_chain(board, preseed, depth):
    """Apply the AI's preseeded move repeatedly while the AI keeps
    landing in its own mancala (extra turn). Return the resulting
    P1-on-move board, or None if the chain hits a missing preseed
    entry or the game ends mid-chain.
    """
    cur = board
    while True:
        pit = preseed.get((cur, 2, depth))
        if pit is None:
            return None
        nb, nplayer = apply_move(cur, 2, pit)
        if is_game_over(nb):
            return None
        if nplayer == 2:
            cur = nb
            continue
        return nb


def _next_preseed_keys(prev_keys, preseed, already_seen, depth):
    """Advance one ply deeper. For each AI-on-move key in `prev_keys`:
      - apply the AI's known response from `preseed` (chasing any
        mancala-landing extra turns),
      - fan out P1's next random choice,
      - collect the resulting AI-on-move boards as new keys.

    Returns keys not already present in `already_seen` (and not game-over).
    """
    new_seen = set()
    new_keys = []
    for key in prev_keys:
        if key not in preseed:
            continue
        board, _, _ = key
        cur = _advance_ai_chain(board, preseed, depth)
        if cur is None:
            continue
        for b_ai in _ai_on_move_after_p1(cur):
            k = (b_ai, 2, depth)
            if k in already_seen or k in new_seen:
                continue
            new_seen.add(k)
            new_keys.append(k)
    return new_keys


# Stage sizes empirically peak around 6 / 31 / 65 boards at depth 10.
# chunksize=1 for the first two stages keeps them load-balanced across
# 8 workers; stage 3 uses chunksize=4 because the per-call IPC cost
# starts to dominate with 65 small tasks.
_PRESEED_CHUNKSIZES = (1, 1, 4)


def _build_preseed(pool, depth):
    """Compute the full three-stage preseed via the pool and return it
    as a `(board, player, depth) -> move` dict. Empty if the opening
    board has no valid P1 moves (never happens in real Mancala but the
    BFS stays total).
    """
    preseed = {}
    seen = set()
    stage_keys = _initial_preseed_keys(depth)
    chunksizes = _PRESEED_CHUNKSIZES

    for i, chunksize in enumerate(chunksizes):
        if not stage_keys:
            break
        seen.update(stage_keys)
        preseed.update(pool.starmap(_preseed_one, stage_keys, chunksize=chunksize))
        # Skip advancing after the final stage; those next-ply keys
        # would be computed but never searched.
        if i + 1 < len(chunksizes):
            stage_keys = _next_preseed_keys(stage_keys, preseed, seen, depth)

    return preseed


# ---------------------------------------------------------------------------
# LPT scheduling
# ---------------------------------------------------------------------------

# Empirical seed -> turns mapping at depth=10 (100-game benchmark
# traces). Used as a length estimator for longest-processing-time-first
# ordering. Unknown seeds (e.g. from a custom --seed) fall back to the
# mean.
_SEED_TURNS_D10 = {
    1: 39, 2: 19, 3: 26, 4: 25, 5: 35, 6: 27, 7: 32, 8: 19, 9: 39,
    10: 33, 11: 35, 12: 32, 13: 29, 14: 40, 15: 25, 16: 31, 17: 25,
    18: 32, 19: 32, 20: 25, 21: 37, 22: 46, 23: 31, 24: 23, 25: 38,
    26: 33, 27: 24, 28: 37, 29: 29, 30: 31, 31: 20, 32: 31, 33: 25,
    34: 19, 35: 31, 36: 50, 37: 37, 38: 39, 39: 21, 40: 27, 41: 29,
    42: 17, 43: 39, 44: 21, 45: 19, 46: 27, 47: 41, 48: 37, 49: 31,
    50: 32, 51: 26, 52: 41, 53: 25, 54: 25, 55: 19, 56: 20, 57: 31,
    58: 26, 59: 29, 60: 28, 61: 31, 62: 25, 63: 31, 64: 31, 65: 33,
    66: 30, 67: 27, 68: 23, 69: 23, 70: 42, 71: 19, 72: 29, 73: 25,
    74: 24, 75: 31, 76: 23, 77: 35, 78: 27, 79: 29, 80: 31, 81: 29,
    82: 26, 83: 34, 84: 43, 85: 29, 86: 39, 87: 28, 88: 27, 89: 44,
    90: 27, 91: 35, 92: 29, 93: 32, 94: 46, 95: 25, 96: 17, 97: 44,
    98: 38, 99: 27, 100: 43,
}
_UNKNOWN_TURNS_EST = 30


def _lpt_order(seeds):
    """Return indices into `seeds` sorted by descending expected turn
    count. Dispatching in this order with `chunksize=1` minimizes the
    slow tail: the longest games start first, and workers pack shorter
    games into whatever capacity remains.
    """
    return sorted(
        range(len(seeds)),
        key=lambda i: _SEED_TURNS_D10.get(seeds[i], _UNKNOWN_TURNS_EST),
        reverse=True,
    )


# ---------------------------------------------------------------------------
# Pool lifecycle
# ---------------------------------------------------------------------------

# Prefer `fork` on macOS: children inherit the already-imported modules,
# skipping the ~50-100 ms per-worker interpreter startup that `spawn`
# pays. Safe here because no threads are alive when the pool is created
# (pure-Python game logic).
try:
    _MP_CTX = mp.get_context("fork")
except ValueError:
    _MP_CTX = mp.get_context()


# Lazy-initialized so importing this module without calling
# run_tournament doesn't pay fork cost.
_POOL = None
_POOL_WORKERS = 0


def _get_pool(n_workers):
    """Return the process-wide pool, rebuilding it if the requested
    worker count differs from the current one.
    """
    global _POOL, _POOL_WORKERS
    if _POOL is not None and _POOL_WORKERS == n_workers:
        return _POOL
    if _POOL is not None:
        _POOL.close()
        _POOL.join()
    _POOL = _MP_CTX.Pool(processes=n_workers)
    _POOL_WORKERS = n_workers
    return _POOL


def _shutdown_pool():
    global _POOL
    if _POOL is not None:
        try:
            _POOL.close()
            _POOL.join()
        except Exception:
            pass
        _POOL = None


atexit.register(_shutdown_pool)


# ---------------------------------------------------------------------------
# Public tournament entry point
# ---------------------------------------------------------------------------

# Monotonic `run_tournament` call counter for per-call worker-cache
# invalidation. Bumping this invalidates every worker's _WORKER_CACHE.
_RUN_EPOCH = 0


def _run_small_batch(depth, seeds):
    """Tiny tournaments (e.g. 1-cpu hosts, or len(seeds) == 1): run
    inline with a fresh local cache. Skips pool + preseed overhead
    that would dominate on such small inputs.
    """
    cache = {}
    return [_play_tournament_game(depth, s, cache) for s in seeds]


def _run_parallel(depth, seeds, n_workers, epoch):
    """Parallel path: build the preseed via the pool, then dispatch
    games in LPT order. Results are reordered to match the caller's
    seed order before return.
    """
    pool = _get_pool(n_workers)
    preseed = _build_preseed(pool, depth)

    order = _lpt_order(seeds)
    sorted_results = pool.starmap(
        _worker_play_game,
        ((depth, seeds[i], epoch, preseed) for i in order),
        chunksize=1,
    )

    results = [None] * len(seeds)
    for pos, orig_idx in enumerate(order):
        results[orig_idx] = sorted_results[pos]
    return results


def run_tournament(depth, seeds):
    """Run ``len(seeds)`` random-vs-alphabeta games at ``depth`` and
    return per-game results plus wall-clock time.

    Returns::

        {
          'winners':    list[int],  # 0 (tie), 1 (P1), 2 (P2) per seed
          'p1_scores':  list[int],
          'p2_scores':  list[int],
          'turns':      list[int],
          'wall_time_s': float,
        }
    """
    global _RUN_EPOCH
    _RUN_EPOCH += 1
    epoch = _RUN_EPOCH

    n_games = len(seeds)
    t0 = time.perf_counter()

    # Cap workers at number of games; for tiny batches fall back to the
    # inline path so spawn + preseed don't dominate.
    n_workers = min(os.cpu_count() or 4, n_games)
    if n_workers <= 1:
        results = _run_small_batch(depth, seeds)
    else:
        results = _run_parallel(depth, seeds, n_workers, epoch)

    wall_time = time.perf_counter() - t0

    return {
        "winners":    [r[0] for r in results],
        "p1_scores":  [r[1] for r in results],
        "p2_scores":  [r[2] for r in results],
        "turns":      [r[3] for r in results],
        "wall_time_s": wall_time,
    }


# ---------------------------------------------------------------------------
# CLI summary + entry point
# ---------------------------------------------------------------------------

def _print_summary(num_games, depth, r):
    """Print the standard stat summary block for a run_tournament result."""
    winners = r["winners"]
    p1_wins = sum(1 for w in winners if w == 1)
    p2_wins = sum(1 for w in winners if w == 2)
    ties = sum(1 for w in winners if w == 0)

    def pct(n):
        return n * 100 // num_games

    print(f"random vs. alphabeta, {num_games} games, depth {depth}")
    print("\nResults:")
    print(f"P1 (random) wins:    {p1_wins} ({pct(p1_wins)}%)")
    print(f"P2 (alphabeta) wins: {p2_wins} ({pct(p2_wins)}%)")
    print(f"Ties:                {ties} ({pct(ties)}%)")
    print(f"Avg turns/game:      {sum(r['turns']) / num_games:.1f}")
    print(f"Avg P1 score:        {sum(r['p1_scores']) / num_games:.1f}")
    print(f"Avg P2 score:        {sum(r['p2_scores']) / num_games:.1f}")
    print(f"Total time:          {r['wall_time_s']:.1f}s")


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_args(args, parser)

    seeds = [args.seed + i for i in range(args.games)]
    r = run_tournament(args.depth, seeds)
    _print_summary(args.games, args.depth, r)


if __name__ == "__main__":
    main()
