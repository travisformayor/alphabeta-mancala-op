"""
Tournament runner for Mancala: alphabeta vs random across many seeded games.

This module is the v2 optimization target. Both the alphabeta player and
the tournament driver itself are in scope. The game rules in `logic.py` and
`minimax_player` in `players.py` (semantic oracle for the equivalence
gate) stay pinned.

The seed implementation imports the v1-final optimized alphabeta from
`players.py` and runs games serially. v2's room lives in parallelism
(multiprocessing), game-loop tightening, and anywhere else the caller
doesn't observe. Only the public contract below is fixed.

Public API:

  run_tournament(depth, seeds) -> dict
      Plays len(seeds) games of random(P1) vs alphabeta(P2) using the
      given depth and seeds. Game `i` uses `seeds[i]` for the random
      player's RNG and starts from a fresh `initial_board()`.
      Returns:
        {
          'winners':    list[int],  # 1 | 2 | 0 (tie), one per game
          'p1_scores':  list[int],
          'p2_scores':  list[int],
          'turns':      list[int],
          'wall_time_s': float,     # time spent in the tournament loop
        }
"""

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


def _play_one(depth, seed):
    """Play a single game and return its per-game record."""
    random.seed(seed)
    board = initial_board()
    player = 1
    turns = 0

    while not is_game_over(board):
        if player == 1:
            pit = random.choice(get_valid_moves(board, player))
        else:
            pit = alphabeta_player(board, player, depth)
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


def run_tournament(depth, seeds):
    winners = []
    p1_scores = []
    p2_scores = []
    turns_list = []

    t0 = time.perf_counter()
    for seed in seeds:
        w, p1, p2, t = _play_one(depth, seed)
        winners.append(w)
        p1_scores.append(p1)
        p2_scores.append(p2)
        turns_list.append(t)
    wall_time = time.perf_counter() - t0

    return {
        "winners": winners,
        "p1_scores": p1_scores,
        "p2_scores": p2_scores,
        "turns": turns_list,
        "wall_time_s": wall_time,
    }
