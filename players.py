"""
Player functions for Mancala: Random, Minimax, and Alpha-Beta.

Citation: The minimax and alpha-beta players were made by first copying 
in the python example code in 'Lecture 15 - Games' and the 'Detailed 
Alpha-Beta Pruning' pdf, and then modifying them to fit this project.
"""

import math
import random

from logic import (
    get_valid_moves,
    apply_move,
    is_game_over,
    evaluate,
)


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


def alphabeta_player(board, player, max_depth, eval_fn=evaluate):
    # Changes from class slide example: same as minimax_player.

    max_player = player

    def max_value(board, current_player, depth, alpha, beta):
        if is_game_over(board) or depth >= max_depth:
            return eval_fn(board, max_player)
        value = -math.inf
        for action in get_valid_moves(board, current_player):
            new_board, next_player = apply_move(board, current_player, action)
            value = max(value, min_value(new_board, next_player, depth + 1, alpha, beta))
            if value >= beta:
                return value
            alpha = max(value, alpha)
        return value

    def min_value(board, current_player, depth, alpha, beta):
        if is_game_over(board) or depth >= max_depth:
            return eval_fn(board, max_player)
        value = math.inf
        for action in get_valid_moves(board, current_player):
            new_board, next_player = apply_move(board, current_player, action)
            value = min(value, max_value(new_board, next_player, depth + 1, alpha, beta))
            if value <= alpha:
                return value
            beta = min(value, beta)
        return value

    # alphabeta_search:
    # loop each valid action, find the opponent min value that is
    # the highest value option. Alpha is updated so later actions
    # can skip work if an earlier action already found a strong result.
    value = -math.inf
    alpha = -math.inf
    beta = math.inf
    best_action = None
    for action in get_valid_moves(board, player):
        new_board, next_player = apply_move(board, player, action)
        child_value = min_value(new_board, next_player, 1, alpha, beta)
        if child_value > value:
            value = child_value
            best_action = action
        alpha = max(value, alpha)
    return best_action
