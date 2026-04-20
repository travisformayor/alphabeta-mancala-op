"""
Player functions for Mancala: Random, Minimax, and Alpha-Beta.

Citation: the minimax and alpha-beta players started from the class-slide
examples ("Lecture 15 - Games" and "Detailed Alpha-Beta Pruning"). The
alphabeta_player in this file has since been heavily specialized for speed
while preserving the minimax values those algorithms return.

==============================================================================
Architecture of `alphabeta_player`
==============================================================================

Speed techniques layered on top of textbook alpha-beta:

  1. Eval-driven move ordering at interior nodes (try high-scoring children
     first so alpha/beta cutoffs fire sooner).
  2. Inline game-over and evaluation: when `eval_fn is logic.evaluate`, swap
     it for a 1-arg straight-line `_fast_eval_pN(board)` that inlines the
     pit sums and mancala diff; when custom, keep a small shim.
  3. Inline `logic.apply_move` as make/unmake on a mutable `buf` list at the
     two layers closest to the leaves, to avoid tuple allocations per node.
  4. Specialize the helpers on two orthogonal axes:
       - max/min side (alpha-beta direction, ordering sense, INF sentinel)
       - default-eval / custom-eval (inline arithmetic vs. shim call)
     giving 4 near-identical helper bodies. Chosen at entry to the call.

At runtime `alphabeta_player` defines two helper functions -- `max_value`
and `min_value` -- using one of two specializations. Each helper body is a
dispatcher keyed on how close `depth` is to `max_depth`:

  ----------------------------------------------------------------------
  depth vs max_depth                   branch in max_value     min_value
  ----------------------------------------------------------------------
  depth >= max_depth                   leaf: _fast_eval        same
  game-over (p1==0 or p2==0)           inline final-score diff same
  next_depth + 2 <  max_depth          "deep ordered"          same
  next_depth + 2 == max_depth          "GGP ordered" (*)       -- (not here)
  next_depth + 1 >= max_depth          "grandparent inline"    same
  otherwise                            fallback: apply_move    same
  ----------------------------------------------------------------------

  (*) The great-grandparent-ordered branch only lives in max_value. Due to
      min/max alternation, min-side calls pass through max-side's GGP
      branch at the relevant depths, so duplicating it on min-side would
      just dead-code on the d7 benchmark.

Why logic.apply_move is inlined (three times per max helper): every inlined
layer replaces one Python stack frame + one `list(board)` + `tuple(b)` round
trip per child. Each re-implementation is paired with a make/unmake undo so
the same `buf` list is reused across siblings. Semantics must match
`logic.apply_move` exactly -- extensive correctness tests during
optimization verified this across thousands of random positions.
"""

import math
import random

from logic import (
    get_valid_moves,
    apply_move,
    is_game_over,
    evaluate,
)


def _first(item):
    """Sort key: first element of a tuple. Hoisted to module scope so it
    is a cheap LOAD_GLOBAL rather than a closure capture."""
    return item[0]


# ---------------------------------------------------------------------------
# Per-player geometry constants
# ---------------------------------------------------------------------------
# Each side's "my pits / my mancala / opposing mancala / opposing pits_end".
# Picked once at `alphabeta_player` entry via `_PLAYER_CONSTANTS[max_player]`.
# Keeping this at module scope means the setup step in `alphabeta_player`
# is a dict lookup instead of a 25-line if/else.
#
# Semantics (see logic.py for the full board layout):
#   pits_start .. pits_end  -- inclusive pit indices belonging to the player
#   mancala                 -- that player's mancala index
#   opp_mancala             -- opponent's mancala index (skipped while sowing)
#   opp_pits_end            -- opponent's last pit index (used for captures)
_PLAYER_CONSTANTS = {
    1: {
        "pits_start": 0, "pits_end": 5, "mancala": 6,
        "opp_mancala": 13, "opp_pits_end": 12,
    },
    2: {
        "pits_start": 7, "pits_end": 12, "mancala": 13,
        "opp_mancala": 6, "opp_pits_end": 5,
    },
}


# ---------------------------------------------------------------------------
# Specialized 1-arg fast evals
# ---------------------------------------------------------------------------
# Equivalent to `logic.evaluate(board, max_player)` for max_player in {1, 2}
# but with max_player baked in, mancala indices captured as literals, and
# the two `sum(generator)` scans from `is_game_over` + `final_score`
# replaced by inline 6-term adds. Works on any sequence (list or tuple) --
# only `__getitem__` is used.
#
# Used when the caller's `eval_fn is logic.evaluate`. Any other eval_fn
# keeps working through a generic shim in `alphabeta_player`.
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


# ===========================================================================
# Players
# ===========================================================================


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
    """Return the best move for `player` via alpha-beta minimax to
    `max_depth` plies. The returned move is equivalent to the textbook
    alpha-beta in `minimax_player`; only the runtime is optimized.

    See the module docstring for the dispatch structure and specialization
    strategy. `logic.py` is the source of truth for game rules; primitives
    are re-implemented inline in the hot helpers and must stay in sync.
    """
    # ----- Setup (cold path; runs once per call) --------------------------

    max_player = player
    INF = math.inf
    NEG_INF = -INF

    # Pick a 1-arg eval: specialized inline version if `eval_fn is evaluate`,
    # else a small shim that locks `max_player` in so the inner helpers can
    # always call `_fast_eval(board)` with a single positional arg.
    _eval_is_default = eval_fn is evaluate
    if _eval_is_default:
        _fast_eval = _fast_eval_p1 if max_player == 1 else _fast_eval_p2
    else:
        _mp = max_player
        _orig_eval = eval_fn
        def _fast_eval(board, _orig=_orig_eval, _mp=_mp):
            return _orig(board, _mp)
    _is_p1_max = (max_player == 1)

    # Geometry for the two sides. "_mx_" = the side that `max_value` acts
    # as, "_mn_" = the side that `min_value` acts as. Each helper sees its
    # own side as "my" and its opponent's side as "grandchild" because the
    # grandchild layer's mover is the opponent.
    _mx = _PLAYER_CONSTANTS[max_player]
    _mn = _PLAYER_CONSTANTS[3 - max_player]  # the other player
    _mx_pits_start, _mx_pits_end = _mx["pits_start"], _mx["pits_end"]
    _mx_mancala, _mx_opp_mancala = _mx["mancala"], _mx["opp_mancala"]
    _mx_opp_pits_end = _mx["opp_pits_end"]
    _mn_pits_start, _mn_pits_end = _mn["pits_start"], _mn["pits_end"]
    _mn_mancala, _mn_opp_mancala = _mn["mancala"], _mn["opp_mancala"]
    _mn_opp_pits_end = _mn["opp_pits_end"]

    # Precomputed `next_player` constants. Since `max_value` always runs
    # with `current_player == max_player` and `min_value` with the opposite,
    # the "next player" after each helper is a constant across the call.
    _max_next_player = 3 - max_player
    _min_next_player = max_player

    # ----- Hot helpers (one of two specializations; both pairs below) -----

    if _eval_is_default:
        # ============ DEFAULT-EVAL SPECIALIZED PAIR ============
        # eval_fn is logic.evaluate, so every `if _eval_is_default:` branch
        # in the search body is resolved to the True arm: inline 6-term
        # pit sums and inline mancala-diff at every eval site. No calls to
        # the `_fast_eval` shim from the hot path.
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
            """Default-eval MAX helper. Returns the maximin value of `board`.

            All globals used on the hot path are captured as default args
            so every lookup is a LOAD_FAST. `_min_value` is patched in via
            `__defaults__` after both helpers are defined (see below).

            Body structure (by dispatch order):

              [A] depth exhausted        -> return _fast_eval(board)
              [B] game over              -> inline final-score diff
              [C] deep ordered           (next_depth + 2 <  max_depth)
              [D] GGP ordered (*)        (next_depth + 2 == max_depth)
              [E] leaf-parent fallback   (next_depth >= max_depth)
              [F] grandparent inline     (next_depth + 1 >= max_depth)
              [G] natural-order fallback (otherwise)

            (*) Great-grandparent branch: after sorting siblings, inline
                two more plies of sow/capture/undo on a mutable `buf` list.
                The inner loops mirror `logic.apply_move` and must track
                alpha/beta cutoffs through both levels. This branch is
                max-only -- by min/max alternation, the matching min-side
                depth is reached via this same branch one frame up.
            """
            # [A] Leaf -- depth exhausted.
            if depth >= _max_depth:
                return _fast_eval(board)

            # [B] Terminal -- inline game-over check + final-score diff.
            _p1 = board[0] + board[1] + board[2] + board[3] + board[4] + board[5]
            _p2 = board[7] + board[8] + board[9] + board[10] + board[11] + board[12]
            if _p1 == 0 or _p2 == 0:
                if _is_p1_max:
                    return (board[6] + _p1) - (board[13] + _p2)
                return (board[13] + _p2) - (board[6] + _p1)

            value = _NEG_INF
            next_depth = depth + 1
            actions = _get_valid_moves(board, current_player)

            # [C] Deep ordered: score children, sort by eval, recurse normally.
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
            # [D] GGP ordered: two plies above the leaves. Sort children
            # by eval, then for each sorted child inline the grandchild
            # layer (MIN) and leaf layer (eval) directly on `buf` via
            # make/unmake -- two fewer Python frames per sibling.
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
            # [E] Leaf-parent fallback: children are leaves. Mostly dead
            # during the d7 benchmark (GGP-ordered catches the len>1 case);
            # live at low-depth correctness gates.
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
            # [F] Grandparent inline (no outer ordering): one ply from the
            # leaves, len<=1 or ordering skipped. Inline the grandchild
            # layer directly on `buf` via make/unmake.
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
            """Default-eval MIN helper. Mirror of the MAX helper, with
            cutoff sense flipped (alpha/beta roles swap, `>`/`<` flip, sort
            ascending instead of descending).

            Branches (by dispatch order):

              [A] depth exhausted        -> return _fast_eval(board)
              [B] game over              -> inline final-score diff
              [C] deep ordered           (next_depth + 1 <  max_depth)
              [E] leaf-parent fallback   (next_depth >= max_depth)
              [F] grandparent inline     (next_depth + 1 >= max_depth)
              [G] natural-order fallback (otherwise)

            No [D] GGP-ordered branch: by min/max alternation at depth 7
            the min-side depth where [D] would fire is unreachable -- the
            enclosing max frame's [D] branch inlines through it. Retained
            asymmetry with MAX is intentional, not oversight.
            """
            # [A] Leaf.
            if depth >= _max_depth:
                return _fast_eval(board)

            # [B] Terminal.
            _p1 = board[0] + board[1] + board[2] + board[3] + board[4] + board[5]
            _p2 = board[7] + board[8] + board[9] + board[10] + board[11] + board[12]
            if _p1 == 0 or _p2 == 0:
                if _is_p1_max:
                    return (board[6] + _p1) - (board[13] + _p2)
                return (board[13] + _p2) - (board[6] + _p1)

            value = _INF
            next_depth = depth + 1
            actions = _get_valid_moves(board, current_player)

            # [C] Deep ordered.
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

        # Patch mutual recursion: each helper's `_min_value` / `_max_value`
        # default-arg slot is filled with the sibling function now that both
        # are defined. Replaces LOAD_DEREF (closure) with LOAD_FAST on the
        # hot recursive dispatch; saves a measurable fraction per node.
        max_value.__defaults__ = max_value.__defaults__[:-1] + (min_value,)
        min_value.__defaults__ = min_value.__defaults__[:-1] + (max_value,)

    else:
        # ============ CUSTOM-EVAL SPECIALIZED PAIR ============
        # `eval_fn` is something other than logic.evaluate. All
        # `if _eval_is_default:` branches in the search body are resolved
        # to the False arm: inline 6-term pit sums and mancala-diff
        # arithmetic dropped; leaf evaluation goes through the 1-arg
        # `_fast_eval` shim defined in alphabeta_player's setup.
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
            """Custom-eval MAX helper. Same branch shape as the default
            variant ([A]-[G] per the module docstring), but every eval
            site goes through `_fast_eval(board)` -- the shim defined in
            `alphabeta_player`'s setup -- instead of inlining arithmetic.
            No `_is_p1_max` argument because the shim bakes `max_player` in.
            """
            # [A] Leaf.
            if depth >= _max_depth:
                return _fast_eval(board)
            # [B] Terminal.
            _p1 = board[0] + board[1] + board[2] + board[3] + board[4] + board[5]
            _p2 = board[7] + board[8] + board[9] + board[10] + board[11] + board[12]
            if _p1 == 0 or _p2 == 0:
                return _fast_eval(board)
            value = _NEG_INF
            next_depth = depth + 1
            actions = _get_valid_moves(board, current_player)
            # [C] Deep ordered.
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
            # [D] GGP ordered (custom-eval variant). Same structure as the
            # default-eval [D] branch; every eval site uses the shim.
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
            # [E] Leaf-parent fallback: children are leaves. Mostly dead
            # during the d7 benchmark (GGP-ordered catches the len>1 case);
            # live at low-depth correctness gates.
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
            # [F] Grandparent inline (no outer ordering): one ply from the
            # leaves, len<=1 or ordering skipped. Inline the grandchild
            # layer directly on `buf` via make/unmake.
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
            """Custom-eval MIN helper. Mirror of the custom MAX helper
            with cutoff sense flipped. No [D] GGP-ordered branch; see the
            default-variant MIN docstring for the reason.
            """
            # [A] Leaf.
            if depth >= _max_depth:
                return _fast_eval(board)
            # [B] Terminal.
            _p1 = board[0] + board[1] + board[2] + board[3] + board[4] + board[5]
            _p2 = board[7] + board[8] + board[9] + board[10] + board[11] + board[12]
            if _p1 == 0 or _p2 == 0:
                return _fast_eval(board)
            value = _INF
            next_depth = depth + 1
            actions = _get_valid_moves(board, current_player)
            # [C] Deep ordered.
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

        # See the matching comment in the default-pair branch above for
        # why we patch mutual recursion via `__defaults__`.
        max_value.__defaults__ = max_value.__defaults__[:-1] + (min_value,)
        min_value.__defaults__ = min_value.__defaults__[:-1] + (max_value,)

    # ----- Root loop -----------------------------------------------------
    # Pick the child with the highest `min_value(...)` value. At max_depth
    # >= 2 we also order the children by eval_fn (same pattern as [C] in
    # the helpers) -- the root is called ~once per AI move, so ordering
    # overhead is paid rarely but propagates a tighter alpha through the
    # entire subtree. The best_action is chosen by strict `>`, matching
    # textbook alpha-beta (first best on ties in visit order).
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
        # max_depth == 1: one ply only, skip the sort (no subtree to prune).
        for action in get_valid_moves(board, player):
            new_board, _np = apply_move(board, player, action)
            child_value = min_value(new_board, _root_next, 1, alpha, beta)
            if child_value > value:
                value = child_value
                best_action = action
            if value > alpha:
                alpha = value
    return best_action
