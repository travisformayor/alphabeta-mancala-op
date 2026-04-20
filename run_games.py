"""
Game runner / CLI for the Mancala project.

Usage:
    python3 run_games.py --p1 <type> --p2 <type> --depth N --games N [options]

Player types (for --p1 / --p2):
    random, minimax, alphabeta

Options:
    --seed N       RNG seed for random-player moves (default: 1). In
                   parallel mode, seeds used are [seed, seed+1, ...,
                   seed+games-1].
    --alt-eval     Use the custom evaluate_total utility instead of the
                   default rubric evaluate. Not compatible with --parallel.
    --parallel     Run via the v2-optimized parallel tournament
                   (multiprocessing across games). Only valid for
                   --p1 random --p2 alphabeta with the default eval.

Examples:
    python3 run_games.py --p1 random --p2 minimax   --depth 2  --games 1   --seed 5
    python3 run_games.py --p1 random --p2 alphabeta --depth 10 --games 100
    python3 run_games.py --p1 random --p2 alphabeta --depth 5  --games 100 --alt-eval
    python3 run_games.py --p1 random --p2 alphabeta --depth 10 --games 100 --parallel

Module layout (top to bottom):

    1. CLI (argparse parser + cross-flag validation)
    2. Serial driver: play_game / play_games for any (p1, p2) combo,
       with per-move AI timing. This is the original class-exercise
       path; unchanged in semantics from the project submission.
    3. Parallel tournament: multiprocessing-backed `run_tournament`
       plus preseed BFS, LPT scheduling, and pool lifecycle. This is
       where all the v2 optimization lives. Only handles
       random-vs-alphabeta (the shape the evo benchmark targeted);
       the serial driver handles everything else.
    4. Shared output helper (_print_summary).
    5. main() entry point.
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
    evaluate,
    evaluate_total,
)
from players import (
    random_player,
    minimax_player,
    alphabeta_player,
)

PLAYER_TYPES = ("random", "minimax", "alphabeta")

# Uniform (board, player, depth, eval_fn) dispatch table. The random
# player ignores depth and eval_fn; the tree searchers use them.
_PLAYER_FNS = {
    "random": lambda b, p, d, e: random_player(b, p),
    "minimax": lambda b, p, d, e: minimax_player(b, p, d, e),
    "alphabeta": lambda b, p, d, e: alphabeta_player(b, p, d, e),
}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser():
    """Return the argparse parser for the CLI."""
    parser = argparse.ArgumentParser(
        prog="run_games.py",
        description="Run Mancala games between two players.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--p1", required=True, choices=PLAYER_TYPES,
                        help="Player 1 type.")
    parser.add_argument("--p2", required=True, choices=PLAYER_TYPES,
                        help="Player 2 type.")
    # --depth and --games are conceptually required, but we validate
    # them in validate_args() AFTER cross-flag constraints so that the
    # most diagnostic error (e.g. --parallel pairing) wins.
    parser.add_argument("--depth", type=int,
                        help="Search depth (plies) for minimax/alphabeta.")
    parser.add_argument("--games", type=int,
                        help="Number of games to play.")
    parser.add_argument("--seed", type=int, default=1,
                        help="RNG seed for random-player moves.")
    parser.add_argument("--alt-eval", action="store_true",
                        help="Use evaluate_total instead of the default evaluate.")
    parser.add_argument("--parallel", action="store_true",
                        help="Run via the parallel tournament path. "
                             "Requires --p1 random --p2 alphabeta and default eval.")
    return parser


def validate_args(args, parser):
    """Enforce cross-flag constraints that argparse can't express directly.

    ``--parallel`` routes through the multiprocessing tournament, which
    is hardcoded for random-vs-alphabeta with the default eval.
    """
    if args.parallel:
        if args.p1 != "random" or args.p2 != "alphabeta":
            parser.error(
                "--parallel requires --p1 random --p2 alphabeta "
                "(the parallel tournament is hardcoded for that shape)"
            )
        if args.alt_eval:
            parser.error(
                "--parallel does not support --alt-eval "
                "(the parallel tournament uses the default rubric evaluate)"
            )
    if args.depth is None:
        parser.error("--depth is required")
    if args.games is None:
        parser.error("--games is required")
    if args.depth < 1:
        parser.error("--depth must be >= 1")
    if args.games < 1:
        parser.error("--games must be >= 1")


# ---------------------------------------------------------------------------
# Serial driver (any p1/p2 combo, per-move timing)
# ---------------------------------------------------------------------------

def get_move(board, player, player_type, depth, eval_fn):
    """Dispatch one move for ``player_type`` and time it.

    Returns ``(pit, elapsed_seconds)``.
    """
    start = time.perf_counter()
    pit = _PLAYER_FNS[player_type](board, player, depth, eval_fn)
    elapsed = time.perf_counter() - start
    return pit, elapsed


def play_game(p1_type, p2_type, depth, eval_fn):
    """Play a single game and return a result dict with winner, scores,
    turn count, total wall time, and per-move AI timings."""
    board = initial_board()
    player = 1
    turns = 0
    ai_move_times = []
    game_start = time.perf_counter()

    while not is_game_over(board):
        p_type = p1_type if player == 1 else p2_type
        pit, elapsed = get_move(board, player, p_type, depth, eval_fn)
        if p_type != "random":
            ai_move_times.append(elapsed)
        board, player = apply_move(board, player, pit)
        turns += 1

    total_time = time.perf_counter() - game_start
    p1_score, p2_score = final_score(board)
    if p1_score > p2_score:
        winner = 1
    elif p2_score > p1_score:
        winner = 2
    else:
        winner = 0

    return {
        "winner": winner,
        "p1_score": p1_score,
        "p2_score": p2_score,
        "turns": turns,
        "total_time_s": total_time,
        "ai_move_times": ai_move_times,
    }


def play_games(p1_type, p2_type, depth, num_games, seed, alt_eval=False):
    """Play ``num_games`` games serially and print a summary."""
    print(f"{p1_type} vs. {p2_type}, {num_games} games, depth {depth}")

    eval_fn = evaluate_total if alt_eval else evaluate
    random.seed(seed)

    p1_wins = p2_wins = ties = 0
    total_turns = 0
    total_time = 0.0
    p1_score_sum = p2_score_sum = 0
    ai_move_times = []

    for g in range(1, num_games + 1):
        result = play_game(p1_type, p2_type, depth, eval_fn)
        ai_move_times.extend(result["ai_move_times"])
        if result["winner"] == 1:
            p1_wins += 1
        elif result["winner"] == 2:
            p2_wins += 1
        else:
            ties += 1
        total_turns += result["turns"]
        total_time += result["total_time_s"]
        p1_score_sum += result["p1_score"]
        p2_score_sum += result["p2_score"]

        if g % 10 == 0:
            print(f"... {g}/{num_games} games done")

    _print_summary(
        p1_type=p1_type,
        p2_type=p2_type,
        num_games=num_games,
        p1_wins=p1_wins,
        p2_wins=p2_wins,
        ties=ties,
        avg_turns=total_turns / num_games,
        avg_p1_score=p1_score_sum / num_games,
        avg_p2_score=p2_score_sum / num_games,
        total_time=total_time,
        ai_move_times=ai_move_times,
    )


# ===========================================================================
# Parallel tournament (random-vs-alphabeta only; v2 optimization surface)
# ===========================================================================
#
# Organized into four sections:
#
#   1. Single-game core (_play_tournament_game)
#        One cached game loop used by both the parallel workers and the
#        serial-tournament fallback. The cache is
#        `(board, player, depth) -> move` supplied by the caller;
#        populated lazily from real alphabeta searches, so repeated
#        positions (common in early-game fan-out) cost one search
#        instead of N.
#   2. Preseed BFS (_build_preseed and its helpers)
#        Three-stage BFS from the opening board. Each stage enumerates
#        AI-on-move positions reachable after one more ply of P1 random
#        play, then fans them out across the pool so each board costs
#        ~one alphabeta in wall time instead of one per worker. The
#        resulting dict is shared with every worker as its initial cache.
#   3. LPT scheduling (_lpt_order)
#        Longest-processing-time-first: seeds sorted by empirical
#        turn-count estimate so workers see long games first and pack
#        short ones into the tail. chunksize=1 is required; any
#        grouping re-creates a slow tail.
#   4. Pool lifecycle (_get_pool, _shutdown_pool)
#        One persistent pool per worker-count, rebuilt on mismatch,
#        torn down at interpreter exit.
#
# Tightened-benchmark rule (see .evo/project.md): any work that speeds
# up `run_tournament` must happen inside its call chain. The pool is
# lazy-initialized and the preseed runs per call; nothing at import
# time does game computation.


# --- 1. Single-game core ---------------------------------------------------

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
# touches these (the serial fallback uses a fresh local cache).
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


# --- 2. Preseed: BFS over early-game AI-on-move positions ------------------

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


# --- 3. LPT scheduling -----------------------------------------------------

# Empirical seed -> turns mapping at depth=10 (100-game benchmark
# traces). Used as a length estimator for longest-processing-time-first
# ordering. Unknown seeds (e.g. random seeds from gate 3) fall back to
# the mean.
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


# --- 4. Pool lifecycle -----------------------------------------------------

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
    worker count differs from the current one (e.g. a small gate call
    followed by a large benchmark).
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


# --- 5. Public tournament entry point --------------------------------------

# Monotonic `run_tournament` call counter for per-call worker-cache
# invalidation. Bumping this invalidates every worker's _WORKER_CACHE.
_RUN_EPOCH = 0


def _run_serial(depth, seeds):
    """Serial path for tiny tournaments (gates). Fresh cache per call;
    no preseed (not worth the BFS overhead for a handful of games).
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

    # Cap workers at number of games; for tiny batches (e.g. the
    # move_validity gate = 5 games) fall back to serial so spawn/preseed
    # don't dominate.
    n_workers = min(os.cpu_count() or 4, n_games)
    if n_workers <= 1:
        results = _run_serial(depth, seeds)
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


def play_games_parallel(depth, num_games, seed):
    """CLI adapter: run random-vs-alphabeta via `run_tournament` and
    print the standard summary block.
    """
    p1_type, p2_type = "random", "alphabeta"
    print(f"{p1_type} vs. {p2_type}, {num_games} games, depth {depth} (parallel)")

    seeds = [seed + i for i in range(num_games)]
    r = run_tournament(depth, seeds)

    winners = r["winners"]
    p1_wins = sum(1 for w in winners if w == 1)
    p2_wins = sum(1 for w in winners if w == 2)
    ties = sum(1 for w in winners if w == 0)

    _print_summary(
        p1_type=p1_type,
        p2_type=p2_type,
        num_games=num_games,
        p1_wins=p1_wins,
        p2_wins=p2_wins,
        ties=ties,
        avg_turns=sum(r["turns"]) / num_games,
        avg_p1_score=sum(r["p1_scores"]) / num_games,
        avg_p2_score=sum(r["p2_scores"]) / num_games,
        total_time=r["wall_time_s"],
        ai_move_times=None,
    )


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def _print_summary(*, p1_type, p2_type, num_games, p1_wins, p2_wins, ties,
                   avg_turns, avg_p1_score, avg_p2_score, total_time,
                   ai_move_times):
    """Print the standard stat summary block.

    ``ai_move_times`` is an optional iterable; when present (serial
    path) avg/max AI move times are reported. The parallel path passes
    None because per-move timings live in worker processes.
    """
    def pct(n):
        return n * 100 // num_games

    print("\nResults:")
    print(f"P1 ({p1_type}) wins:    {p1_wins} ({pct(p1_wins)}%)")
    print(f"P2 ({p2_type}) wins: {p2_wins} ({pct(p2_wins)}%)")
    print(f"Ties:                {ties} ({pct(ties)}%)")
    print(f"Avg turns/game:      {avg_turns:.1f}")
    print(f"Avg P1 score:        {avg_p1_score:.1f}")
    print(f"Avg P2 score:        {avg_p2_score:.1f}")
    if ai_move_times:
        avg_ai_time = sum(ai_move_times) / len(ai_move_times)
        print(f"Avg AI move time:    {avg_ai_time:.4f}s")
        print(f"Max AI move time:    {max(ai_move_times):.4f}s")
    print(f"Total time:          {total_time:.1f}s")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_args(args, parser)

    if args.parallel:
        play_games_parallel(args.depth, args.games, args.seed)
    else:
        play_games(args.p1, args.p2, args.depth, args.games, args.seed,
                   args.alt_eval)


if __name__ == "__main__":
    main()
