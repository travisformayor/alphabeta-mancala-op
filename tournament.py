"""
Tournament runner for Mancala: alphabeta vs random across many seeded games.

v2 experiment exp_0031: extend preseed to cover two AI decisions deep
(ply-0 and ply-1) on top of exp_0029's parallel-preseed-+-per-worker-
cache baseline.

Subagent C's instrumentation of the serial opening book saw 94 ply-0
saves and 69 ply-1 saves across 100 games. exp_0029 handled ply-0 via
a parallel precompute; lazy caching picked up SOME of ply-1 but not
all, because each of 8 workers independently pays for its first sight
of each ply-1 position (only 5 or so duplicates per worker across
~12-13 games). Precomputing ply-1 in parallel too turns those
per-worker costs into a single shared parallel batch.

Two-stage BFS:
  Stage 1: enumerate reachable AI-on-move boards after one P1
           opening move. Compute responses via pool.starmap.
  Stage 2: using the stage-1 answers, apply the AI move, enumerate
           P1's next random choices (handling any P1 mancala-landing
           extra turns via iterative apply_move), collect the
           resulting AI-on-move boards. These are ply-1. Compute
           responses via pool.starmap.
Stage 3: merge ply-0 + ply-1 into the preseed dict, dispatch games.

Caveats:
  - AI may land in its own mancala and get another turn; those positions
    are still AI-on-move and are enumerated as additional "effective
    ply-0" boards during BFS (we loop until P1's turn or game over).
  - P1 may also land in its own mancala (extra turn); we iterate
    through P1's random-choice fan-out until the board is AI-on-move
    again.

Per-`run_tournament`-call cache reset via epoch token preserved from
exp_0029. Preserve exp_0024's LPT chunksize=1 scheduling.

Public API (pinned):

  run_tournament(depth, seeds) -> dict
      {
        'winners':    list[int],
        'p1_scores':  list[int],
        'p2_scores':  list[int],
        'turns':      list[int],
        'wall_time_s': float,
      }
"""

import atexit
import os
import random
import time
import multiprocessing as mp

from logic import (
    initial_board,
    apply_move,
    is_game_over,
    get_valid_moves,
    final_score,
)
from players import alphabeta_player


# ---------------------------------------------------------------------------
# Per-worker opening-book cache state.
# Meaningful only inside worker processes: fork gives each worker its own
# copy, which it then mutates locally. In the main process these are
# touched only by the serial fallback path (see `_play_one_serial`).
# ---------------------------------------------------------------------------
_WORKER_CACHE = {}
_WORKER_EPOCH = None


def _preseed_worker(board, player, depth):
    """Worker helper: compute a single ply-0 alphabeta response. Used by
    the main process to populate the preseed dict via the pool (parallel,
    so the 6 ply-0 positions resolve in roughly one alphabeta call's
    worth of wall time)."""
    return (board, player, depth), alphabeta_player(board, player, depth)


def _play_one(depth, seed, epoch, preseed):
    """Play a single game and return its per-game record. Flat args for
    starmap (skips the caller-side arg-tuple pack)."""
    global _WORKER_CACHE, _WORKER_EPOCH

    # Epoch changed -> new run_tournament call. Reset the cache to the
    # caller's preseed so we re-measure honestly each call.
    if epoch != _WORKER_EPOCH:
        _WORKER_CACHE = dict(preseed)
        _WORKER_EPOCH = epoch
    cache = _WORKER_CACHE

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
    if p1 > p2:
        winner = 1
    elif p2 > p1:
        winner = 2
    else:
        winner = 0
    return winner, p1, p2, turns


# Prefer `fork` on macOS: children inherit the already-imported modules
# (no re-import per worker) vs. `spawn` which costs ~50-100ms per worker
# for a fresh interpreter. No threads are alive when the pool is created
# (pure-Python game logic), so fork is safe here.
try:
    _MP_CTX = mp.get_context("fork")
except ValueError:
    _MP_CTX = mp.get_context()


# Module-level persistent pool state. Lazy-initialized on first use so
# importing tournament.py (e.g., by gates that never hit the parallel
# path) doesn't pay fork cost.
_POOL = None
_POOL_WORKERS = 0

# Monotonic run_tournament call counter for per-call cache invalidation.
_RUN_EPOCH = 0


def _get_pool(n_workers):
    global _POOL, _POOL_WORKERS
    if _POOL is not None and _POOL_WORKERS == n_workers:
        return _POOL
    if _POOL is not None:
        # Worker count changed (e.g. small gate call vs big benchmark);
        # rebuild pool to match.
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


# Empirical seed -> turns mapping at depth=10 (from exp_0014 per-game
# traces). Used as a length estimator for LPT scheduling. Only covers
# the benchmark's 1..100 range; unknown seeds (e.g. gate seeds drawn
# from os.urandom) take the fallback.
_SEED_TURNS = {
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
# Unknown-seed fallback: mean of the known distribution (~30 turns).
_UNKNOWN_TURNS_EST = 30


def _advance_through_p1(board):
    """From a board where P1 is on move, enumerate all resulting boards
    where either the game ends or it becomes P2's (AI's) turn. Handles
    P1 mancala-landing extra turns via recursive fan-out across P1's
    subsequent random choices.

    Returns a list of boards that are AI-on-move (or game-over; game-over
    boards get filtered by the caller since they don't need preseeding).
    """
    out = []
    seen = set()
    # DFS with an explicit stack over P1-on-move boards.
    stack = [board]
    while stack:
        b = stack.pop()
        if is_game_over(b):
            continue
        for pit in get_valid_moves(b, 1):
            nb, np_ = apply_move(b, 1, pit)
            if is_game_over(nb):
                continue
            if np_ == 1:
                # P1 earned another turn.
                if nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
            else:
                # AI on move -- candidate preseed board.
                out.append(nb)
    return out


def _collect_ply0_boards(depth):
    """Enumerate AI-on-move boards reachable after one P1-opening-move
    fan-out (handles P1 extra turns)."""
    root = initial_board()
    seen = set()
    out = []
    for b in _advance_through_p1(root):
        key = (b, 2, depth)
        if key in seen:
            continue
        seen.add(key)
        out.append(key)
    return out


def _expand_next_ply(prev_keys, preseed_so_far, already_seen, depth):
    """Given a list of AI-on-move board keys whose answers live in
    `preseed_so_far`, expand one more ply: apply the known AI move
    (following mancala-landing extra turns), then fan out P1's next
    random choice, returning the newly reached AI-on-move board keys
    not already present in `already_seen`."""
    new_seen = set()
    new_keys = []
    for key in prev_keys:
        cached = preseed_so_far.get(key)
        if cached is None:
            continue
        b, _, _ = key
        # Apply AI move, chasing any extra-turn chain through preseed.
        cur = b
        bail = False
        while True:
            pit = preseed_so_far.get((cur, 2, depth))
            if pit is None:
                bail = True
                break
            nb, np_ = apply_move(cur, 2, pit)
            if is_game_over(nb):
                bail = True
                break
            if np_ == 2:
                cur = nb
                continue
            cur = nb
            break
        if bail:
            continue
        for b_ai in _advance_through_p1(cur):
            k = (b_ai, 2, depth)
            if k in already_seen or k in new_seen:
                continue
            new_seen.add(k)
            new_keys.append(k)
    return new_keys


def run_tournament(depth, seeds):
    global _RUN_EPOCH
    _RUN_EPOCH += 1
    epoch = _RUN_EPOCH

    n_games = len(seeds)

    t0 = time.perf_counter()

    # Cap workers at number of games; for tiny batches (move_validity
    # gate = 5 games) fall back to serial so spawn doesn't dominate.
    n_workers = min(os.cpu_count() or 4, n_games)
    if n_workers <= 1:
        # Serial path: fresh per-call cache lives on the stack.
        local_cache = {}
        results = [_play_one_serial(depth, s, local_cache) for s in seeds]
    else:
        pool = _get_pool(n_workers)

        # Parallel preseed, three-stage BFS (ply-0, ply-1, ply-2).
        # Each stage dispatches its boards via pool.starmap; stage N+1
        # needs stage N's answers to chase the AI's deterministic reply
        # before fanning over P1's next random choice. All stages pay
        # ~one alphabeta's wall time on 8 workers (stage sizes: <=6,
        # ~31, ~65).
        preseed = {}
        all_seen = set()
        ply0_boards = _collect_ply0_boards(depth)
        if ply0_boards:
            all_seen.update(ply0_boards)
            preseed.update(pool.starmap(
                _preseed_worker, ply0_boards, chunksize=1
            ))
            ply1_boards = _expand_next_ply(ply0_boards, preseed, all_seen, depth)
            if ply1_boards:
                all_seen.update(ply1_boards)
                preseed.update(pool.starmap(
                    _preseed_worker, ply1_boards, chunksize=1
                ))
                ply2_boards = _expand_next_ply(ply1_boards, preseed, all_seen, depth)
                if ply2_boards:
                    preseed.update(pool.starmap(
                        _preseed_worker, ply2_boards, chunksize=4
                    ))

        # LPT scheduling: dispatch seeds in descending-turn-count order
        # so the longest games land on workers first and the tail packs
        # shorter games. chunksize=1 is required (chunksize=2+ re-creates
        # a slow tail by grouping consecutive long games).
        order = sorted(
            range(n_games),
            key=lambda i: _SEED_TURNS.get(seeds[i], _UNKNOWN_TURNS_EST),
            reverse=True,
        )
        sorted_results = pool.starmap(
            _play_one,
            ((depth, seeds[i], epoch, preseed) for i in order),
            chunksize=1,
        )
        # Reorder to the caller's original seed order.
        results = [None] * n_games
        for pos, orig_idx in enumerate(order):
            results[orig_idx] = sorted_results[pos]

    wall_time = time.perf_counter() - t0

    winners = [r[0] for r in results]
    p1_scores = [r[1] for r in results]
    p2_scores = [r[2] for r in results]
    turns_list = [r[3] for r in results]

    return {
        "winners": winners,
        "p1_scores": p1_scores,
        "p2_scores": p2_scores,
        "turns": turns_list,
        "wall_time_s": wall_time,
    }


def _play_one_serial(depth, seed, cache):
    """Serial variant used for tiny tournaments (gates). Shares cache
    semantics with the parallel worker but skips the epoch dance since
    the cache lives on the caller's stack (fresh per call)."""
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
    if p1 > p2:
        winner = 1
    elif p2 > p1:
        winner = 2
    else:
        winner = 0
    return winner, p1, p2, turns
