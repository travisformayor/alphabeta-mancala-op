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


# Specialized single-arg fast evals: identical return value to
# `logic.evaluate(board, max_player)` but with max_player baked in as a
# constant, the mancala indices captured at module load, and the two
# `sum(generator)` scans that `is_game_over` + `final_score` would each do
# replaced by a single inlined 6-term add. Works on lists and tuples alike
# (only `__getitem__` is used). Used only when the caller's eval_fn is
# literally logic.evaluate; anything else routes through the generic
# two-arg call path so custom eval_fns (e.g. evaluate_total) keep working.
def _fast_eval_p1(b):
    p1 = b[0] + b[1] + b[2] + b[3] + b[4] + b[5]
    p2 = b[7] + b[8] + b[9] + b[10] + b[11] + b[12]
    if p1 == 0 or p2 == 0:
        return (b[6] + p1) - (b[13] + p2)
    return b[6] - b[13]


def _fast_eval_p2(b):
    p1 = b[0] + b[1] + b[2] + b[3] + b[4] + b[5]
    p2 = b[7] + b[8] + b[9] + b[10] + b[11] + b[12]
    if p1 == 0 or p2 == 0:
        return (b[13] + p2) - (b[6] + p1)
    return b[13] - b[6]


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
    #
    # Move ordering: at internal nodes whose children are themselves
    # internal (next_depth < max_depth), pre-expand all children once,
    # call eval_fn on each resulting board, and sort so the most promising
    # move is visited first (descending for max, ascending for min).
    #
    # Eval specialization (exp_0060): the `_eval_is_default` flag is
    # constant for the whole alphabeta_player call but was consulted at
    # several hot sites. We inline two specialized helper pairs directly
    # inside alphabeta_player (no factory layer) and dispatch at entry.
    # Default-side helpers have all `if _eval_is_default:` branches
    # resolved to True (inline compute kept, _fast_eval shim dropped);
    # custom-side helpers have all branches resolved to False.

    max_player = player
    INF = math.inf
    NEG_INF = -INF

    _eval_is_default = eval_fn is evaluate
    if _eval_is_default:
        _fast_eval = _fast_eval_p1 if max_player == 1 else _fast_eval_p2
    else:
        _mp = max_player
        _orig_eval = eval_fn
        def _fast_eval(board, _orig=_orig_eval, _mp=_mp):
            return _orig(board, _mp)
    _is_p1_max = (max_player == 1)

    if max_player == 1:
        _mx_pits_start = 0
        _mx_pits_end = 5
        _mx_mancala = 6
        _mx_opp_mancala = 13
        _mx_opp_pits_end = 12
        _mn_pits_start = 7
        _mn_pits_end = 12
        _mn_mancala = 13
        _mn_opp_mancala = 6
        _mn_opp_pits_end = 5
    else:
        _mx_pits_start = 7
        _mx_pits_end = 12
        _mx_mancala = 13
        _mx_opp_mancala = 6
        _mx_opp_pits_end = 5
        _mn_pits_start = 0
        _mn_pits_end = 5
        _mn_mancala = 6
        _mn_opp_mancala = 13
        _mn_opp_pits_end = 12

    _max_next_player = 2 if max_player == 1 else 1
    _min_next_player = max_player

    if _eval_is_default:
        # -------------- Default-eval specialized helpers --------------
        # All `if _eval_is_default:` branches resolved to True arm.
        def max_value(board, current_player, depth, alpha, beta,
                      _get_valid_moves=get_valid_moves,
                      _apply_move=apply_move,
                      _is_p1_max=_is_p1_max,
                      _max_depth=max_depth,
                      _NEG_INF=NEG_INF,
                      _INF=INF,
                      _fast_eval=_fast_eval,
                      _my_pits_start=_mx_pits_start,
                      _my_pits_end=_mx_pits_end,
                      _my_mancala=_mx_mancala,
                      _opp_mancala=_mx_opp_mancala,
                      _opp_pits_end=_mx_opp_pits_end,
                      _gc_pits_start=_mn_pits_start,
                      _gc_pits_end=_mn_pits_end,
                      _gc_mancala=_mn_mancala,
                      _gc_opp_mancala=_mn_opp_mancala,
                      _gc_opp_pits_end=_mn_opp_pits_end,
                      _next_player=_max_next_player,
                      _min_value=None):
            if depth >= _max_depth:
                return _fast_eval(board)
            _p1 = board[0] + board[1] + board[2] + board[3] + board[4] + board[5]
            _p2 = board[7] + board[8] + board[9] + board[10] + board[11] + board[12]
            if _p1 == 0 or _p2 == 0:
                if _is_p1_max:
                    return (board[6] + _p1) - (board[13] + _p2)
                return (board[13] + _p2) - (board[6] + _p1)
            value = _NEG_INF
            next_depth = depth + 1
            actions = _get_valid_moves(board, current_player)
            if next_depth + 2 < _max_depth and len(actions) > 1:
                scored = []
                for action in actions:
                    new_board, _np = _apply_move(board, current_player, action)
                    scored.append((_fast_eval(new_board), new_board))
                scored.sort(key=_first, reverse=True)
                for _score, new_board in scored:
                    child = _min_value(new_board, _next_player, next_depth, alpha, beta)
                    if child > value:
                        if child >= beta:
                            return child
                        value = child
                        if child > alpha:
                            alpha = child
            elif next_depth + 2 == _max_depth and len(actions) > 1:
                scored = []
                for action in actions:
                    new_board, _np = _apply_move(board, current_player, action)
                    scored.append((_fast_eval(new_board), new_board))
                scored.sort(key=_first, reverse=True)
                for _score, new_board in scored:
                    mp1 = new_board[0] + new_board[1] + new_board[2] + new_board[3] + new_board[4] + new_board[5]
                    mp2 = new_board[7] + new_board[8] + new_board[9] + new_board[10] + new_board[11] + new_board[12]
                    if mp1 == 0 or mp2 == 0:
                        if _is_p1_max:
                            child = (new_board[6] + mp1) - (new_board[13] + mp2)
                        else:
                            child = (new_board[13] + mp2) - (new_board[6] + mp1)
                    else:
                        buf = list(new_board)
                        sub_value = _INF
                        sub_beta = beta
                        for gc_pit in range(1, 7):
                            gc_board_pos = _gc_pits_start + gc_pit - 1
                            gc_stones = buf[gc_board_pos]
                            if gc_stones == 0:
                                continue
                            buf[gc_board_pos] = 0
                            gc_pos = gc_board_pos
                            gc_rem = gc_stones
                            while gc_rem > 0:
                                gc_pos += 1
                                if gc_pos == _gc_opp_mancala:
                                    gc_pos += 1
                                if gc_pos >= 14:
                                    gc_pos = 0
                                buf[gc_pos] += 1
                                gc_rem -= 1
                            gc_captured = False
                            gc_opposite_pos = -1
                            gc_opponent_stones = 0
                            if _gc_pits_start <= gc_pos <= _gc_pits_end and buf[gc_pos] == 1:
                                gc_opposite_pos = _gc_opp_pits_end - (gc_pos - _gc_pits_start)
                                gc_opponent_stones = buf[gc_opposite_pos]
                                if gc_opponent_stones > 0:
                                    buf[_gc_mancala] += 1 + gc_opponent_stones
                                    buf[gc_pos] = 0
                                    buf[gc_opposite_pos] = 0
                                    gc_captured = True

                            gcp1 = buf[0] + buf[1] + buf[2] + buf[3] + buf[4] + buf[5]
                            gcp2 = buf[7] + buf[8] + buf[9] + buf[10] + buf[11] + buf[12]
                            if gcp1 == 0 or gcp2 == 0:
                                if _is_p1_max:
                                    gc_child = (buf[6] + gcp1) - (buf[13] + gcp2)
                                else:
                                    gc_child = (buf[13] + gcp2) - (buf[6] + gcp1)
                            else:
                                gg_value = _NEG_INF
                                for ggc_pit in range(1, 7):
                                    ggc_board_pos = _my_pits_start + ggc_pit - 1
                                    ggc_stones = buf[ggc_board_pos]
                                    if ggc_stones == 0:
                                        continue
                                    buf[ggc_board_pos] = 0
                                    ggc_pos = ggc_board_pos
                                    ggc_rem = ggc_stones
                                    while ggc_rem > 0:
                                        ggc_pos += 1
                                        if ggc_pos == _opp_mancala:
                                            ggc_pos += 1
                                        if ggc_pos >= 14:
                                            ggc_pos = 0
                                        buf[ggc_pos] += 1
                                        ggc_rem -= 1
                                    ggc_captured = False
                                    ggc_opposite_pos = -1
                                    ggc_opponent_stones = 0
                                    if _my_pits_start <= ggc_pos <= _my_pits_end and buf[ggc_pos] == 1:
                                        ggc_opposite_pos = _opp_pits_end - (ggc_pos - _my_pits_start)
                                        ggc_opponent_stones = buf[ggc_opposite_pos]
                                        if ggc_opponent_stones > 0:
                                            buf[_my_mancala] += 1 + ggc_opponent_stones
                                            buf[ggc_pos] = 0
                                            buf[ggc_opposite_pos] = 0
                                            ggc_captured = True

                                    lp1 = buf[0] + buf[1] + buf[2] + buf[3] + buf[4] + buf[5]
                                    lp2 = buf[7] + buf[8] + buf[9] + buf[10] + buf[11] + buf[12]
                                    if lp1 == 0 or lp2 == 0:
                                        if _is_p1_max:
                                            leaf_val = (buf[6] + lp1) - (buf[13] + lp2)
                                        else:
                                            leaf_val = (buf[13] + lp2) - (buf[6] + lp1)
                                    else:
                                        if _is_p1_max:
                                            leaf_val = buf[6] - buf[13]
                                        else:
                                            leaf_val = buf[13] - buf[6]

                                    if ggc_captured:
                                        buf[ggc_opposite_pos] = ggc_opponent_stones
                                        buf[ggc_pos] = 1
                                        buf[_my_mancala] -= 1 + ggc_opponent_stones
                                    ggc_rem = ggc_stones
                                    while ggc_rem > 0:
                                        buf[ggc_pos] -= 1
                                        ggc_pos -= 1
                                        if ggc_pos < 0:
                                            ggc_pos = 13
                                        if ggc_pos == _opp_mancala:
                                            ggc_pos -= 1
                                        ggc_rem -= 1
                                    buf[ggc_board_pos] = ggc_stones

                                    if leaf_val > gg_value:
                                        if leaf_val >= sub_beta:
                                            gg_value = leaf_val
                                            break
                                        gg_value = leaf_val
                                gc_child = gg_value

                            if gc_captured:
                                buf[gc_opposite_pos] = gc_opponent_stones
                                buf[gc_pos] = 1
                                buf[_gc_mancala] -= 1 + gc_opponent_stones
                            gc_rem = gc_stones
                            while gc_rem > 0:
                                buf[gc_pos] -= 1
                                gc_pos -= 1
                                if gc_pos < 0:
                                    gc_pos = 13
                                if gc_pos == _gc_opp_mancala:
                                    gc_pos -= 1
                                gc_rem -= 1
                            buf[gc_board_pos] = gc_stones

                            if gc_child < sub_value:
                                if gc_child <= alpha:
                                    sub_value = gc_child
                                    break
                                sub_value = gc_child
                                if gc_child < sub_beta:
                                    sub_beta = gc_child
                        child = sub_value

                    if child > value:
                        if child >= beta:
                            return child
                        value = child
                        if child > alpha:
                            alpha = child
            elif next_depth >= _max_depth:
                for action in actions:
                    new_board, next_player = _apply_move(board, current_player, action)
                    child = _min_value(new_board, next_player, next_depth, alpha, beta)
                    if child > value:
                        if child >= beta:
                            return child
                        value = child
                        if child > alpha:
                            alpha = child
            elif next_depth + 1 >= _max_depth:
                buf = list(board)
                for pit in range(1, 7):
                    board_pos = _my_pits_start + pit - 1
                    stones = buf[board_pos]
                    if stones == 0:
                        continue
                    buf[board_pos] = 0
                    pos = board_pos
                    rem = stones
                    while rem > 0:
                        pos += 1
                        if pos == _opp_mancala:
                            pos += 1
                        if pos >= 14:
                            pos = 0
                        buf[pos] += 1
                        rem -= 1
                    captured = False
                    opposite_pos = -1
                    opponent_stones = 0
                    if _my_pits_start <= pos <= _my_pits_end and buf[pos] == 1:
                        opposite_pos = _opp_pits_end - (pos - _my_pits_start)
                        opponent_stones = buf[opposite_pos]
                        if opponent_stones > 0:
                            buf[_my_mancala] += 1 + opponent_stones
                            buf[pos] = 0
                            buf[opposite_pos] = 0
                            captured = True

                    p1_sum = buf[0] + buf[1] + buf[2] + buf[3] + buf[4] + buf[5]
                    p2_sum = buf[7] + buf[8] + buf[9] + buf[10] + buf[11] + buf[12]
                    if p1_sum == 0 or p2_sum == 0:
                        if _is_p1_max:
                            child = (buf[6] + p1_sum) - (buf[13] + p2_sum)
                        else:
                            child = (buf[13] + p2_sum) - (buf[6] + p1_sum)
                    else:
                        sub_value = _INF
                        for gc_pit in range(1, 7):
                            gc_board_pos = _gc_pits_start + gc_pit - 1
                            gc_stones = buf[gc_board_pos]
                            if gc_stones == 0:
                                continue
                            buf[gc_board_pos] = 0
                            gc_pos = gc_board_pos
                            gc_rem = gc_stones
                            while gc_rem > 0:
                                gc_pos += 1
                                if gc_pos == _gc_opp_mancala:
                                    gc_pos += 1
                                if gc_pos >= 14:
                                    gc_pos = 0
                                buf[gc_pos] += 1
                                gc_rem -= 1
                            gc_captured = False
                            gc_opposite_pos = -1
                            gc_opponent_stones = 0
                            if _gc_pits_start <= gc_pos <= _gc_pits_end and buf[gc_pos] == 1:
                                gc_opposite_pos = _gc_opp_pits_end - (gc_pos - _gc_pits_start)
                                gc_opponent_stones = buf[gc_opposite_pos]
                                if gc_opponent_stones > 0:
                                    buf[_gc_mancala] += 1 + gc_opponent_stones
                                    buf[gc_pos] = 0
                                    buf[gc_opposite_pos] = 0
                                    gc_captured = True
                            _gp1 = buf[0] + buf[1] + buf[2] + buf[3] + buf[4] + buf[5]
                            _gp2 = buf[7] + buf[8] + buf[9] + buf[10] + buf[11] + buf[12]
                            if _gp1 == 0 or _gp2 == 0:
                                if _is_p1_max:
                                    gc_val = (buf[6] + _gp1) - (buf[13] + _gp2)
                                else:
                                    gc_val = (buf[13] + _gp2) - (buf[6] + _gp1)
                            else:
                                if _is_p1_max:
                                    gc_val = buf[6] - buf[13]
                                else:
                                    gc_val = buf[13] - buf[6]
                            if gc_captured:
                                buf[gc_opposite_pos] = gc_opponent_stones
                                buf[gc_pos] = 1
                                buf[_gc_mancala] -= 1 + gc_opponent_stones
                            gc_rem = gc_stones
                            while gc_rem > 0:
                                buf[gc_pos] -= 1
                                gc_pos -= 1
                                if gc_pos < 0:
                                    gc_pos = 13
                                if gc_pos == _gc_opp_mancala:
                                    gc_pos -= 1
                                gc_rem -= 1
                            buf[gc_board_pos] = gc_stones
                            if gc_val < sub_value:
                                if gc_val <= alpha:
                                    sub_value = gc_val
                                    break
                                sub_value = gc_val
                        child = sub_value

                    if captured:
                        buf[opposite_pos] = opponent_stones
                        buf[pos] = 1
                        buf[_my_mancala] -= 1 + opponent_stones
                    rem = stones
                    while rem > 0:
                        buf[pos] -= 1
                        pos -= 1
                        if pos < 0:
                            pos = 13
                        if pos == _opp_mancala:
                            pos -= 1
                        rem -= 1
                    buf[board_pos] = stones

                    if child > value:
                        if child >= beta:
                            return child
                        value = child
                        if child > alpha:
                            alpha = child
            else:
                for action in actions:
                    new_board, next_player = _apply_move(board, current_player, action)
                    child = _min_value(new_board, next_player, next_depth, alpha, beta)
                    if child > value:
                        if child >= beta:
                            return child
                        value = child
                        if child > alpha:
                            alpha = child
            return value

        def min_value(board, current_player, depth, alpha, beta,
                      _get_valid_moves=get_valid_moves,
                      _apply_move=apply_move,
                      _is_p1_max=_is_p1_max,
                      _max_depth=max_depth,
                      _INF=INF,
                      _NEG_INF=NEG_INF,
                      _fast_eval=_fast_eval,
                      _my_pits_start=_mn_pits_start,
                      _my_pits_end=_mn_pits_end,
                      _my_mancala=_mn_mancala,
                      _opp_mancala=_mn_opp_mancala,
                      _opp_pits_end=_mn_opp_pits_end,
                      _gc_pits_start=_mx_pits_start,
                      _gc_pits_end=_mx_pits_end,
                      _gc_mancala=_mx_mancala,
                      _gc_opp_mancala=_mx_opp_mancala,
                      _gc_opp_pits_end=_mx_opp_pits_end,
                      _next_player=_min_next_player,
                      _max_value=None):
            if depth >= _max_depth:
                return _fast_eval(board)
            _p1 = board[0] + board[1] + board[2] + board[3] + board[4] + board[5]
            _p2 = board[7] + board[8] + board[9] + board[10] + board[11] + board[12]
            if _p1 == 0 or _p2 == 0:
                if _is_p1_max:
                    return (board[6] + _p1) - (board[13] + _p2)
                return (board[13] + _p2) - (board[6] + _p1)
            value = _INF
            next_depth = depth + 1
            actions = _get_valid_moves(board, current_player)
            if next_depth + 1 < _max_depth and len(actions) > 1:
                scored = []
                for action in actions:
                    new_board, _np = _apply_move(board, current_player, action)
                    scored.append((_fast_eval(new_board), new_board))
                scored.sort(key=_first)
                for _score, new_board in scored:
                    child = _max_value(new_board, _next_player, next_depth, alpha, beta)
                    if child < value:
                        if child <= alpha:
                            return child
                        value = child
                        if child < beta:
                            beta = child
            elif next_depth >= _max_depth:
                for action in actions:
                    new_board, next_player = _apply_move(board, current_player, action)
                    child = _max_value(new_board, next_player, next_depth, alpha, beta)
                    if child < value:
                        if child <= alpha:
                            return child
                        value = child
                        if child < beta:
                            beta = child
            elif next_depth + 1 >= _max_depth:
                buf = list(board)
                for pit in range(1, 7):
                    board_pos = _my_pits_start + pit - 1
                    stones = buf[board_pos]
                    if stones == 0:
                        continue
                    buf[board_pos] = 0
                    pos = board_pos
                    rem = stones
                    while rem > 0:
                        pos += 1
                        if pos == _opp_mancala:
                            pos += 1
                        if pos >= 14:
                            pos = 0
                        buf[pos] += 1
                        rem -= 1
                    captured = False
                    opposite_pos = -1
                    opponent_stones = 0
                    if _my_pits_start <= pos <= _my_pits_end and buf[pos] == 1:
                        opposite_pos = _opp_pits_end - (pos - _my_pits_start)
                        opponent_stones = buf[opposite_pos]
                        if opponent_stones > 0:
                            buf[_my_mancala] += 1 + opponent_stones
                            buf[pos] = 0
                            buf[opposite_pos] = 0
                            captured = True

                    p1_sum = buf[0] + buf[1] + buf[2] + buf[3] + buf[4] + buf[5]
                    p2_sum = buf[7] + buf[8] + buf[9] + buf[10] + buf[11] + buf[12]
                    if p1_sum == 0 or p2_sum == 0:
                        if _is_p1_max:
                            child = (buf[6] + p1_sum) - (buf[13] + p2_sum)
                        else:
                            child = (buf[13] + p2_sum) - (buf[6] + p1_sum)
                    else:
                        sub_value = _NEG_INF
                        for gc_pit in range(1, 7):
                            gc_board_pos = _gc_pits_start + gc_pit - 1
                            gc_stones = buf[gc_board_pos]
                            if gc_stones == 0:
                                continue
                            buf[gc_board_pos] = 0
                            gc_pos = gc_board_pos
                            gc_rem = gc_stones
                            while gc_rem > 0:
                                gc_pos += 1
                                if gc_pos == _gc_opp_mancala:
                                    gc_pos += 1
                                if gc_pos >= 14:
                                    gc_pos = 0
                                buf[gc_pos] += 1
                                gc_rem -= 1
                            gc_captured = False
                            gc_opposite_pos = -1
                            gc_opponent_stones = 0
                            if _gc_pits_start <= gc_pos <= _gc_pits_end and buf[gc_pos] == 1:
                                gc_opposite_pos = _gc_opp_pits_end - (gc_pos - _gc_pits_start)
                                gc_opponent_stones = buf[gc_opposite_pos]
                                if gc_opponent_stones > 0:
                                    buf[_gc_mancala] += 1 + gc_opponent_stones
                                    buf[gc_pos] = 0
                                    buf[gc_opposite_pos] = 0
                                    gc_captured = True
                            _gp1 = buf[0] + buf[1] + buf[2] + buf[3] + buf[4] + buf[5]
                            _gp2 = buf[7] + buf[8] + buf[9] + buf[10] + buf[11] + buf[12]
                            if _gp1 == 0 or _gp2 == 0:
                                if _is_p1_max:
                                    gc_val = (buf[6] + _gp1) - (buf[13] + _gp2)
                                else:
                                    gc_val = (buf[13] + _gp2) - (buf[6] + _gp1)
                            else:
                                if _is_p1_max:
                                    gc_val = buf[6] - buf[13]
                                else:
                                    gc_val = buf[13] - buf[6]
                            if gc_captured:
                                buf[gc_opposite_pos] = gc_opponent_stones
                                buf[gc_pos] = 1
                                buf[_gc_mancala] -= 1 + gc_opponent_stones
                            gc_rem = gc_stones
                            while gc_rem > 0:
                                buf[gc_pos] -= 1
                                gc_pos -= 1
                                if gc_pos < 0:
                                    gc_pos = 13
                                if gc_pos == _gc_opp_mancala:
                                    gc_pos -= 1
                                gc_rem -= 1
                            buf[gc_board_pos] = gc_stones
                            if gc_val > sub_value:
                                if gc_val >= beta:
                                    sub_value = gc_val
                                    break
                                sub_value = gc_val
                        child = sub_value

                    if captured:
                        buf[opposite_pos] = opponent_stones
                        buf[pos] = 1
                        buf[_my_mancala] -= 1 + opponent_stones
                    rem = stones
                    while rem > 0:
                        buf[pos] -= 1
                        pos -= 1
                        if pos < 0:
                            pos = 13
                        if pos == _opp_mancala:
                            pos -= 1
                        rem -= 1
                    buf[board_pos] = stones

                    if child < value:
                        if child <= alpha:
                            return child
                        value = child
                        if child < beta:
                            beta = child
            else:
                for action in actions:
                    new_board, next_player = _apply_move(board, current_player, action)
                    child = _max_value(new_board, next_player, next_depth, alpha, beta)
                    if child < value:
                        if child <= alpha:
                            return child
                        value = child
                        if child < beta:
                            beta = child
            return value

        max_value.__defaults__ = max_value.__defaults__[:-1] + (min_value,)
        min_value.__defaults__ = min_value.__defaults__[:-1] + (max_value,)

    else:
        # -------------- Custom-eval specialized helpers --------------
        # All `if _eval_is_default:` branches resolved to False arm
        # (inline compute dropped, _fast_eval shim kept).
        def max_value(board, current_player, depth, alpha, beta,
                      _get_valid_moves=get_valid_moves,
                      _apply_move=apply_move,
                      _max_depth=max_depth,
                      _NEG_INF=NEG_INF,
                      _INF=INF,
                      _fast_eval=_fast_eval,
                      _my_pits_start=_mx_pits_start,
                      _my_pits_end=_mx_pits_end,
                      _my_mancala=_mx_mancala,
                      _opp_mancala=_mx_opp_mancala,
                      _opp_pits_end=_mx_opp_pits_end,
                      _gc_pits_start=_mn_pits_start,
                      _gc_pits_end=_mn_pits_end,
                      _gc_mancala=_mn_mancala,
                      _gc_opp_mancala=_mn_opp_mancala,
                      _gc_opp_pits_end=_mn_opp_pits_end,
                      _next_player=_max_next_player,
                      _min_value=None):
            if depth >= _max_depth:
                return _fast_eval(board)
            _p1 = board[0] + board[1] + board[2] + board[3] + board[4] + board[5]
            _p2 = board[7] + board[8] + board[9] + board[10] + board[11] + board[12]
            if _p1 == 0 or _p2 == 0:
                return _fast_eval(board)
            value = _NEG_INF
            next_depth = depth + 1
            actions = _get_valid_moves(board, current_player)
            if next_depth + 2 < _max_depth and len(actions) > 1:
                scored = []
                for action in actions:
                    new_board, _np = _apply_move(board, current_player, action)
                    scored.append((_fast_eval(new_board), new_board))
                scored.sort(key=_first, reverse=True)
                for _score, new_board in scored:
                    child = _min_value(new_board, _next_player, next_depth, alpha, beta)
                    if child > value:
                        if child >= beta:
                            return child
                        value = child
                        if child > alpha:
                            alpha = child
            elif next_depth + 2 == _max_depth and len(actions) > 1:
                scored = []
                for action in actions:
                    new_board, _np = _apply_move(board, current_player, action)
                    scored.append((_fast_eval(new_board), new_board))
                scored.sort(key=_first, reverse=True)
                for _score, new_board in scored:
                    mp1 = new_board[0] + new_board[1] + new_board[2] + new_board[3] + new_board[4] + new_board[5]
                    mp2 = new_board[7] + new_board[8] + new_board[9] + new_board[10] + new_board[11] + new_board[12]
                    if mp1 == 0 or mp2 == 0:
                        child = _fast_eval(new_board)
                    else:
                        buf = list(new_board)
                        sub_value = _INF
                        sub_beta = beta
                        for gc_pit in range(1, 7):
                            gc_board_pos = _gc_pits_start + gc_pit - 1
                            gc_stones = buf[gc_board_pos]
                            if gc_stones == 0:
                                continue
                            buf[gc_board_pos] = 0
                            gc_pos = gc_board_pos
                            gc_rem = gc_stones
                            while gc_rem > 0:
                                gc_pos += 1
                                if gc_pos == _gc_opp_mancala:
                                    gc_pos += 1
                                if gc_pos >= 14:
                                    gc_pos = 0
                                buf[gc_pos] += 1
                                gc_rem -= 1
                            gc_captured = False
                            gc_opposite_pos = -1
                            gc_opponent_stones = 0
                            if _gc_pits_start <= gc_pos <= _gc_pits_end and buf[gc_pos] == 1:
                                gc_opposite_pos = _gc_opp_pits_end - (gc_pos - _gc_pits_start)
                                gc_opponent_stones = buf[gc_opposite_pos]
                                if gc_opponent_stones > 0:
                                    buf[_gc_mancala] += 1 + gc_opponent_stones
                                    buf[gc_pos] = 0
                                    buf[gc_opposite_pos] = 0
                                    gc_captured = True

                            gcp1 = buf[0] + buf[1] + buf[2] + buf[3] + buf[4] + buf[5]
                            gcp2 = buf[7] + buf[8] + buf[9] + buf[10] + buf[11] + buf[12]
                            if gcp1 == 0 or gcp2 == 0:
                                gc_child = _fast_eval(buf)
                            else:
                                gg_value = _NEG_INF
                                for ggc_pit in range(1, 7):
                                    ggc_board_pos = _my_pits_start + ggc_pit - 1
                                    ggc_stones = buf[ggc_board_pos]
                                    if ggc_stones == 0:
                                        continue
                                    buf[ggc_board_pos] = 0
                                    ggc_pos = ggc_board_pos
                                    ggc_rem = ggc_stones
                                    while ggc_rem > 0:
                                        ggc_pos += 1
                                        if ggc_pos == _opp_mancala:
                                            ggc_pos += 1
                                        if ggc_pos >= 14:
                                            ggc_pos = 0
                                        buf[ggc_pos] += 1
                                        ggc_rem -= 1
                                    ggc_captured = False
                                    ggc_opposite_pos = -1
                                    ggc_opponent_stones = 0
                                    if _my_pits_start <= ggc_pos <= _my_pits_end and buf[ggc_pos] == 1:
                                        ggc_opposite_pos = _opp_pits_end - (ggc_pos - _my_pits_start)
                                        ggc_opponent_stones = buf[ggc_opposite_pos]
                                        if ggc_opponent_stones > 0:
                                            buf[_my_mancala] += 1 + ggc_opponent_stones
                                            buf[ggc_pos] = 0
                                            buf[ggc_opposite_pos] = 0
                                            ggc_captured = True

                                    leaf_val = _fast_eval(buf)

                                    if ggc_captured:
                                        buf[ggc_opposite_pos] = ggc_opponent_stones
                                        buf[ggc_pos] = 1
                                        buf[_my_mancala] -= 1 + ggc_opponent_stones
                                    ggc_rem = ggc_stones
                                    while ggc_rem > 0:
                                        buf[ggc_pos] -= 1
                                        ggc_pos -= 1
                                        if ggc_pos < 0:
                                            ggc_pos = 13
                                        if ggc_pos == _opp_mancala:
                                            ggc_pos -= 1
                                        ggc_rem -= 1
                                    buf[ggc_board_pos] = ggc_stones

                                    if leaf_val > gg_value:
                                        if leaf_val >= sub_beta:
                                            gg_value = leaf_val
                                            break
                                        gg_value = leaf_val
                                gc_child = gg_value

                            if gc_captured:
                                buf[gc_opposite_pos] = gc_opponent_stones
                                buf[gc_pos] = 1
                                buf[_gc_mancala] -= 1 + gc_opponent_stones
                            gc_rem = gc_stones
                            while gc_rem > 0:
                                buf[gc_pos] -= 1
                                gc_pos -= 1
                                if gc_pos < 0:
                                    gc_pos = 13
                                if gc_pos == _gc_opp_mancala:
                                    gc_pos -= 1
                                gc_rem -= 1
                            buf[gc_board_pos] = gc_stones

                            if gc_child < sub_value:
                                if gc_child <= alpha:
                                    sub_value = gc_child
                                    break
                                sub_value = gc_child
                                if gc_child < sub_beta:
                                    sub_beta = gc_child
                        child = sub_value

                    if child > value:
                        if child >= beta:
                            return child
                        value = child
                        if child > alpha:
                            alpha = child
            elif next_depth >= _max_depth:
                for action in actions:
                    new_board, next_player = _apply_move(board, current_player, action)
                    child = _min_value(new_board, next_player, next_depth, alpha, beta)
                    if child > value:
                        if child >= beta:
                            return child
                        value = child
                        if child > alpha:
                            alpha = child
            elif next_depth + 1 >= _max_depth:
                buf = list(board)
                for pit in range(1, 7):
                    board_pos = _my_pits_start + pit - 1
                    stones = buf[board_pos]
                    if stones == 0:
                        continue
                    buf[board_pos] = 0
                    pos = board_pos
                    rem = stones
                    while rem > 0:
                        pos += 1
                        if pos == _opp_mancala:
                            pos += 1
                        if pos >= 14:
                            pos = 0
                        buf[pos] += 1
                        rem -= 1
                    captured = False
                    opposite_pos = -1
                    opponent_stones = 0
                    if _my_pits_start <= pos <= _my_pits_end and buf[pos] == 1:
                        opposite_pos = _opp_pits_end - (pos - _my_pits_start)
                        opponent_stones = buf[opposite_pos]
                        if opponent_stones > 0:
                            buf[_my_mancala] += 1 + opponent_stones
                            buf[pos] = 0
                            buf[opposite_pos] = 0
                            captured = True

                    p1_sum = buf[0] + buf[1] + buf[2] + buf[3] + buf[4] + buf[5]
                    p2_sum = buf[7] + buf[8] + buf[9] + buf[10] + buf[11] + buf[12]
                    if p1_sum == 0 or p2_sum == 0:
                        child = _fast_eval(buf)
                    else:
                        sub_value = _INF
                        for gc_pit in range(1, 7):
                            gc_board_pos = _gc_pits_start + gc_pit - 1
                            gc_stones = buf[gc_board_pos]
                            if gc_stones == 0:
                                continue
                            buf[gc_board_pos] = 0
                            gc_pos = gc_board_pos
                            gc_rem = gc_stones
                            while gc_rem > 0:
                                gc_pos += 1
                                if gc_pos == _gc_opp_mancala:
                                    gc_pos += 1
                                if gc_pos >= 14:
                                    gc_pos = 0
                                buf[gc_pos] += 1
                                gc_rem -= 1
                            gc_captured = False
                            gc_opposite_pos = -1
                            gc_opponent_stones = 0
                            if _gc_pits_start <= gc_pos <= _gc_pits_end and buf[gc_pos] == 1:
                                gc_opposite_pos = _gc_opp_pits_end - (gc_pos - _gc_pits_start)
                                gc_opponent_stones = buf[gc_opposite_pos]
                                if gc_opponent_stones > 0:
                                    buf[_gc_mancala] += 1 + gc_opponent_stones
                                    buf[gc_pos] = 0
                                    buf[gc_opposite_pos] = 0
                                    gc_captured = True
                            gc_val = _fast_eval(buf)
                            if gc_captured:
                                buf[gc_opposite_pos] = gc_opponent_stones
                                buf[gc_pos] = 1
                                buf[_gc_mancala] -= 1 + gc_opponent_stones
                            gc_rem = gc_stones
                            while gc_rem > 0:
                                buf[gc_pos] -= 1
                                gc_pos -= 1
                                if gc_pos < 0:
                                    gc_pos = 13
                                if gc_pos == _gc_opp_mancala:
                                    gc_pos -= 1
                                gc_rem -= 1
                            buf[gc_board_pos] = gc_stones
                            if gc_val < sub_value:
                                if gc_val <= alpha:
                                    sub_value = gc_val
                                    break
                                sub_value = gc_val
                        child = sub_value

                    if captured:
                        buf[opposite_pos] = opponent_stones
                        buf[pos] = 1
                        buf[_my_mancala] -= 1 + opponent_stones
                    rem = stones
                    while rem > 0:
                        buf[pos] -= 1
                        pos -= 1
                        if pos < 0:
                            pos = 13
                        if pos == _opp_mancala:
                            pos -= 1
                        rem -= 1
                    buf[board_pos] = stones

                    if child > value:
                        if child >= beta:
                            return child
                        value = child
                        if child > alpha:
                            alpha = child
            else:
                for action in actions:
                    new_board, next_player = _apply_move(board, current_player, action)
                    child = _min_value(new_board, next_player, next_depth, alpha, beta)
                    if child > value:
                        if child >= beta:
                            return child
                        value = child
                        if child > alpha:
                            alpha = child
            return value

        def min_value(board, current_player, depth, alpha, beta,
                      _get_valid_moves=get_valid_moves,
                      _apply_move=apply_move,
                      _max_depth=max_depth,
                      _INF=INF,
                      _NEG_INF=NEG_INF,
                      _fast_eval=_fast_eval,
                      _my_pits_start=_mn_pits_start,
                      _my_pits_end=_mn_pits_end,
                      _my_mancala=_mn_mancala,
                      _opp_mancala=_mn_opp_mancala,
                      _opp_pits_end=_mn_opp_pits_end,
                      _gc_pits_start=_mx_pits_start,
                      _gc_pits_end=_mx_pits_end,
                      _gc_mancala=_mx_mancala,
                      _gc_opp_mancala=_mx_opp_mancala,
                      _gc_opp_pits_end=_mx_opp_pits_end,
                      _next_player=_min_next_player,
                      _max_value=None):
            if depth >= _max_depth:
                return _fast_eval(board)
            _p1 = board[0] + board[1] + board[2] + board[3] + board[4] + board[5]
            _p2 = board[7] + board[8] + board[9] + board[10] + board[11] + board[12]
            if _p1 == 0 or _p2 == 0:
                return _fast_eval(board)
            value = _INF
            next_depth = depth + 1
            actions = _get_valid_moves(board, current_player)
            if next_depth + 1 < _max_depth and len(actions) > 1:
                scored = []
                for action in actions:
                    new_board, _np = _apply_move(board, current_player, action)
                    scored.append((_fast_eval(new_board), new_board))
                scored.sort(key=_first)
                for _score, new_board in scored:
                    child = _max_value(new_board, _next_player, next_depth, alpha, beta)
                    if child < value:
                        if child <= alpha:
                            return child
                        value = child
                        if child < beta:
                            beta = child
            elif next_depth >= _max_depth:
                for action in actions:
                    new_board, next_player = _apply_move(board, current_player, action)
                    child = _max_value(new_board, next_player, next_depth, alpha, beta)
                    if child < value:
                        if child <= alpha:
                            return child
                        value = child
                        if child < beta:
                            beta = child
            elif next_depth + 1 >= _max_depth:
                buf = list(board)
                for pit in range(1, 7):
                    board_pos = _my_pits_start + pit - 1
                    stones = buf[board_pos]
                    if stones == 0:
                        continue
                    buf[board_pos] = 0
                    pos = board_pos
                    rem = stones
                    while rem > 0:
                        pos += 1
                        if pos == _opp_mancala:
                            pos += 1
                        if pos >= 14:
                            pos = 0
                        buf[pos] += 1
                        rem -= 1
                    captured = False
                    opposite_pos = -1
                    opponent_stones = 0
                    if _my_pits_start <= pos <= _my_pits_end and buf[pos] == 1:
                        opposite_pos = _opp_pits_end - (pos - _my_pits_start)
                        opponent_stones = buf[opposite_pos]
                        if opponent_stones > 0:
                            buf[_my_mancala] += 1 + opponent_stones
                            buf[pos] = 0
                            buf[opposite_pos] = 0
                            captured = True

                    p1_sum = buf[0] + buf[1] + buf[2] + buf[3] + buf[4] + buf[5]
                    p2_sum = buf[7] + buf[8] + buf[9] + buf[10] + buf[11] + buf[12]
                    if p1_sum == 0 or p2_sum == 0:
                        child = _fast_eval(buf)
                    else:
                        sub_value = _NEG_INF
                        for gc_pit in range(1, 7):
                            gc_board_pos = _gc_pits_start + gc_pit - 1
                            gc_stones = buf[gc_board_pos]
                            if gc_stones == 0:
                                continue
                            buf[gc_board_pos] = 0
                            gc_pos = gc_board_pos
                            gc_rem = gc_stones
                            while gc_rem > 0:
                                gc_pos += 1
                                if gc_pos == _gc_opp_mancala:
                                    gc_pos += 1
                                if gc_pos >= 14:
                                    gc_pos = 0
                                buf[gc_pos] += 1
                                gc_rem -= 1
                            gc_captured = False
                            gc_opposite_pos = -1
                            gc_opponent_stones = 0
                            if _gc_pits_start <= gc_pos <= _gc_pits_end and buf[gc_pos] == 1:
                                gc_opposite_pos = _gc_opp_pits_end - (gc_pos - _gc_pits_start)
                                gc_opponent_stones = buf[gc_opposite_pos]
                                if gc_opponent_stones > 0:
                                    buf[_gc_mancala] += 1 + gc_opponent_stones
                                    buf[gc_pos] = 0
                                    buf[gc_opposite_pos] = 0
                                    gc_captured = True
                            gc_val = _fast_eval(buf)
                            if gc_captured:
                                buf[gc_opposite_pos] = gc_opponent_stones
                                buf[gc_pos] = 1
                                buf[_gc_mancala] -= 1 + gc_opponent_stones
                            gc_rem = gc_stones
                            while gc_rem > 0:
                                buf[gc_pos] -= 1
                                gc_pos -= 1
                                if gc_pos < 0:
                                    gc_pos = 13
                                if gc_pos == _gc_opp_mancala:
                                    gc_pos -= 1
                                gc_rem -= 1
                            buf[gc_board_pos] = gc_stones
                            if gc_val > sub_value:
                                if gc_val >= beta:
                                    sub_value = gc_val
                                    break
                                sub_value = gc_val
                        child = sub_value

                    if captured:
                        buf[opposite_pos] = opponent_stones
                        buf[pos] = 1
                        buf[_my_mancala] -= 1 + opponent_stones
                    rem = stones
                    while rem > 0:
                        buf[pos] -= 1
                        pos -= 1
                        if pos < 0:
                            pos = 13
                        if pos == _opp_mancala:
                            pos -= 1
                        rem -= 1
                    buf[board_pos] = stones

                    if child < value:
                        if child <= alpha:
                            return child
                        value = child
                        if child < beta:
                            beta = child
            else:
                for action in actions:
                    new_board, next_player = _apply_move(board, current_player, action)
                    child = _max_value(new_board, next_player, next_depth, alpha, beta)
                    if child < value:
                        if child <= alpha:
                            return child
                        value = child
                        if child < beta:
                            beta = child
            return value

        max_value.__defaults__ = max_value.__defaults__[:-1] + (min_value,)
        min_value.__defaults__ = min_value.__defaults__[:-1] + (max_value,)

    # alphabeta_search:
    value = -INF
    alpha = -INF
    beta = INF
    best_action = None
    _root_next = _max_next_player
    if max_depth >= 2:
        scored = []
        for action in get_valid_moves(board, player):
            new_board, _np = apply_move(board, player, action)
            scored.append((_fast_eval(new_board), action, new_board))
        scored.sort(key=_first, reverse=True)
        for _score, action, new_board in scored:
            child_value = min_value(new_board, _root_next, 1, alpha, beta)
            if child_value > value:
                value = child_value
                best_action = action
            if value > alpha:
                alpha = value
    else:
        for action in get_valid_moves(board, player):
            new_board, _np = apply_move(board, player, action)
            child_value = min_value(new_board, _root_next, 1, alpha, beta)
            if child_value > value:
                value = child_value
                best_action = action
            if value > alpha:
                alpha = value
    return best_action


# Sort key helper.
def _first(item):
    return item[0]
