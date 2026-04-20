"""
Player functions for Mancala: Random, Minimax, and Alpha-Beta.

Public API (used by run_games.py):

  random_player(board, player) -> pit
  minimax_player(board, player, max_depth, eval_fn=evaluate) -> pit
  alphabeta_player(board, player, max_depth, eval_fn=evaluate) -> pit

The minimax and alpha-beta players started from the class-slide examples
("Lecture 15 - Games" and "Detailed Alpha-Beta Pruning"). Minimax is kept
in its textbook form for the project rubric; the alpha-beta player has
been heavily specialized for speed and lives in `_alphabeta_fast.py`
(see that module's docstring for the architecture). Its public signature
and return values are unchanged -- only the runtime is optimized.
"""

import math
import random

from logic import (
    get_valid_moves,
    apply_move,
    is_game_over,
    evaluate,
)

# Re-export the optimized alpha-beta player. Implementation is in
# _alphabeta_fast.py to keep this file focused on the public player API.
from _alphabeta_fast import alphabeta_player  # noqa: F401


def random_player(board, player):
    return random.choice(get_valid_moves(board, player))


def minimax_player(board, player, max_depth, eval_fn=evaluate):
    # Changes from class slide example:
    # 1. Single `state` split into board and current_player.
    # 2. Custom evaluation function override option.
    # 3. Always evaluate from the perspective of the max player.
    # 4. Stop not just at the end of the game but also at custom depths.

    max_player = player

    def max_value(board, current_player, depth):
        if is_game_over(board) or depth >= max_depth:
            return eval_fn(board, max_player)
        value = -math.inf
        for action in get_valid_moves(board, current_player):
            # apply_move to get the new board and next player.
            new_board, next_player = apply_move(board, current_player, action)
            value = max(value, min_value(new_board, next_player, depth + 1))
        return value

    def min_value(board, current_player, depth):
        if is_game_over(board) or depth >= max_depth:
            return eval_fn(board, max_player)
        value = math.inf
        for action in get_valid_moves(board, current_player):
            new_board, next_player = apply_move(board, current_player, action)
            value = min(value, max_value(new_board, next_player, depth + 1))
        return value

    # minimax_decision:
    # loop each valid action, find the opponent min
    # value that is the highest value option.
    value = -math.inf
    best_action = None
    for action in get_valid_moves(board, player):
        new_board, next_player = apply_move(board, player, action)
        child_value = min_value(new_board, next_player, 1)
        if child_value > value:
            value = child_value
            best_action = action
    return best_action
