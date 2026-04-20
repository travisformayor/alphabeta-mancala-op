"""
Optimized alpha-beta player for Mancala.

Imported and re-exported by `players.py`; external callers should use
`from players import alphabeta_player`, not import from here directly.

Citation: this started from the class-slide example ("Detailed Alpha-Beta
Pruning") and has been heavily specialized for speed while preserving the
minimax values that textbook alpha-beta returns.

==============================================================================
Architecture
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
  5. List-returning, per-player-specialized `_apply_move_list_p1/p2` for
     the one-layer-down apply sites (deep-ordered [C], leaf-parent [E],
     fallback [G]). Each specialization bakes its side's geometry as
     literals, skips the `if player == 1` dispatch, and returns a plain
     `list` instead of `tuple(b)` -- saving one 14-element tuple build
     per child. The sow loop's `if pos == opp_mancala: pos += 1` /
     `if pos >= 14: pos = 0` pair is replaced by a single indexed read
     into a precomputed `_NEXT_P1` / `_NEXT_P2` lookup table.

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
# Specialized get_valid_moves (per-player, unrolled)
# ---------------------------------------------------------------------------
# Equivalent to `logic.get_valid_moves(board, 1 or 2)` but with the pit
# indices unrolled (6 unconditional bounds-known reads + 6 conditional
# appends) and no `for i in range(6)` loop overhead / no intermediate
# `pits` tuple lookup. Bound once at helper entry as `_my_valid`.
def _valid_moves_p1(b):
    r = []
    if b[0]: r.append(1)
    if b[1]: r.append(2)
    if b[2]: r.append(3)
    if b[3]: r.append(4)
    if b[4]: r.append(5)
    if b[5]: r.append(6)
    return r


def _valid_moves_p2(b):
    r = []
    if b[7]: r.append(1)
    if b[8]: r.append(2)
    if b[9]: r.append(3)
    if b[10]: r.append(4)
    if b[11]: r.append(5)
    if b[12]: r.append(6)
    return r


# ---------------------------------------------------------------------------
# List-returning apply_move (representation optimization, ported from exp_0017)
# ---------------------------------------------------------------------------
# `logic.apply_move` does `b = list(board)` + mutate + `return (tuple(b), ...)`.
# The final `tuple(b)` walks the 14 ints and builds an immutable container
# every single time. Inside alphabeta's deep-ordered [C] / leaf-parent [E] /
# fallback branches we only use the resulting board for indexed reads in
# `_fast_eval(new_board)` and as input to the next apply / min_value call --
# neither requires an immutable board. Returning a plain list skips that
# final tuple allocation.
#
# Per-player specialization bakes `my_pits_start`, `my_mancala`, and
# `opp_mancala` in as literals; the caller picks the right pair once at
# `alphabeta_player` entry.
#
# _NEXT_P1[pos] / _NEXT_P2[pos] = next sow position, with opponent-mancala
# skip and wrap folded into a single indexed read per stone. Replaces two
# conditional branches (`if pos == opp_mancala: pos += 1` + `if pos >= 14:
# pos = 0`) with one tuple load.
#
#   P1 sow path: 0->1->2->3->4->5->6->7->8->9->10->11->12->0->...
#   P2 sow path: 0->1->2->3->4->5->7->8->9->10->11->12->13->0->...
#                                     ^- skip 6
# Index 13 is never visited during a P1 sow; index 6 never during P2. Those
# slots carry safe dummy values.
#
# Semantics must remain identical to logic.apply_move: same sowing rules,
# same opponent-mancala skip, same capture rule, same next-player return.
# Only the return container type differs.
_NEXT_P1 = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0, 0)  # 13 never visited
_NEXT_P2 = (1, 2, 3, 4, 5, 7, 7, 8, 9, 10, 11, 12, 13, 0)  # 6 never visited

# Reverse-direction tables for make/unmake: walking pos *backward* during
# the undo of an inline sow loop. Same skip rules as _NEXT but reversed
# (skips the opp_mancala on backward walks too). Used by the grandparent
# [F] / GGP [D] inline branches when undoing a sow.
#   P1 unsow: 0->12 (wrap -1->13 then skip 13->12), 1->0, ..., 12->11
#   P2 unsow: 0->13, 1->0, ..., 5->4, 7->5 (skip 6), 8->7, ..., 13->12
_PREV_P1 = (12, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)  # 13 never visited
_PREV_P2 = (13, 0, 1, 2, 3, 4, 5, 5, 7, 8, 9, 10, 11, 12)  # 6 never visited


def _apply_move_list_p1(board, pit, _NEXT=_NEXT_P1):
    """Player-1 specialized apply_move (list-returning). Uses _NEXT_P1
    sowing lookup to avoid per-stone skip/wrap branches."""
    b = list(board)
    board_pos = pit - 1  # my_pits_start = 0
    stones = b[board_pos]
    b[board_pos] = 0

    pos = board_pos
    while stones > 0:
        pos = _NEXT[pos]
        b[pos] += 1
        stones -= 1

    # Capture if last stone landed in our empty pit (pos in 0..5, stone count 1)
    if pos <= 5 and b[pos] == 1:
        opposite_pos = 12 - pos  # opp_pits_end(12) - (pos - 0)
        opponent_stones = b[opposite_pos]
        if opponent_stones > 0:
            b[6] += 1 + opponent_stones
            b[pos] = 0
            b[opposite_pos] = 0

    return (b, 2)


def _apply_move_list_p2(board, pit, _NEXT=_NEXT_P2):
    """Player-2 specialized apply_move (list-returning). Uses _NEXT_P2
    sowing lookup to avoid per-stone skip/wrap branches."""
    b = list(board)
    board_pos = 6 + pit  # my_pits_start = 7; 7 + pit - 1 = 6 + pit
    stones = b[board_pos]
    b[board_pos] = 0

    pos = board_pos
    while stones > 0:
        pos = _NEXT[pos]
        b[pos] += 1
        stones -= 1

    # Capture if last stone landed in our empty pit (pos in 7..12, stone count 1)
    if 7 <= pos <= 12 and b[pos] == 1:
        opposite_pos = 12 - pos  # opp_pits_end(5) - (pos - 7) simplifies to 12-pos
        opponent_stones = b[opposite_pos]
        if opponent_stones > 0:
            b[13] += 1 + opponent_stones
            b[pos] = 0
            b[opposite_pos] = 0

    return (b, 1)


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

    # [B] terminal-eval helper bound once per alphabeta_player call.
    # Skips the 12-add pit-sum recomputation inside _fast_eval by
    # taking pre-computed _p1/_p2 from the caller. Identical
    # semantics to _fast_eval_pN's terminal branch for default eval,
    # and falls back to _fast_eval for custom eval_fn. One extra
    # Python call per [B] hit, but 12 fewer adds.
    if _eval_is_default:
        if _is_p1_max:
            def _term_eval(b, p1, p2):
                return (b[6] + p1) - (b[13] + p2)
        else:
            def _term_eval(b, p1, p2):
                return (b[13] + p2) - (b[6] + p1)
    else:
        def _term_eval(b, p1, p2, _fe=_fast_eval):
            return _fe(b)

    # Pick per-player specialized apply_move. max_value always moves as
    # max_player; min_value always moves as the opponent. Binding the
    # right specialization once avoids the `if player == 1` branch per call,
    # and the list-returning variants skip `tuple(b)` per child (see
    # _apply_move_list_pN docstrings).
    if _is_p1_max:
        _mx_apply = _apply_move_list_p1
        _mn_apply = _apply_move_list_p2
        _mx_next = _NEXT_P1
        _mn_next = _NEXT_P2
        _mx_prev = _PREV_P1
        _mn_prev = _PREV_P2
        _mx_valid = _valid_moves_p1
        _mn_valid = _valid_moves_p2
    else:
        _mx_apply = _apply_move_list_p2
        _mn_apply = _apply_move_list_p1
        _mx_next = _NEXT_P2
        _mn_next = _NEXT_P1
        _mx_prev = _PREV_P2
        _mn_prev = _PREV_P1
        _mx_valid = _valid_moves_p2
        _mn_valid = _valid_moves_p1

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

    # ----- Unified hot helpers (works for both default and custom eval) ----
    # Every eval site calls `_fast_eval(board)`. When eval_fn is the default
    # `logic.evaluate`, `_fast_eval` is the specialized 1-arg `_fast_eval_p1`
    # or `_fast_eval_p2` picked above -- a direct function call with no
    # extra wrapping. When eval_fn is custom, `_fast_eval` is the thin shim
    # that binds max_player into the user's eval_fn. Same helper bodies
    # serve both paths.
    def max_value(board, current_player, depth, alpha, beta,
                  _get_valid_moves=_mx_valid,
                  _apply_move=_mx_apply,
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
                  _my_next=_mx_next,
                  _my_prev=_mx_prev,
                  _gc_next=_mn_next,
                  _gc_prev=_mn_prev,
                  _next_player=_max_next_player,
                  _term=_term_eval,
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
            # Pre-bound terminal eval reuses already-computed _p1/_p2
            # sums -- saves the 12-add recomputation inside _fast_eval.
            # Still one Python call, but its body is 1 line.
            return _term(board, _p1, _p2)
        value = _NEG_INF
        next_depth = depth + 1
        actions = _get_valid_moves(board)
        # [C] Deep ordered.
        if next_depth + 2 < _max_depth and len(actions) > 1:
            scored = []
            for action in actions:
                new_board, _np = _apply_move(board, action)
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
                new_board, _np = _apply_move(board, action)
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
                            gc_pos = _gc_next[gc_pos]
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
                                    ggc_pos = _my_next[ggc_pos]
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
                                    ggc_pos = _my_prev[ggc_pos]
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
                            gc_pos = _gc_prev[gc_pos]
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
                new_board, next_player = _apply_move(board, action)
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
                    pos = _my_next[pos]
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
                            gc_pos = _gc_next[gc_pos]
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
                            gc_pos = _gc_prev[gc_pos]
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
                    pos = _my_prev[pos]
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
                new_board, next_player = _apply_move(board, action)
                child = _min_value(new_board, next_player, next_depth, alpha, beta)
                if child > value:
                    if child >= beta:
                        return child
                    value = child
                    if child > alpha:
                        alpha = child
        return value

    def min_value(board, current_player, depth, alpha, beta,
                  _get_valid_moves=_mn_valid,
                  _apply_move=_mn_apply,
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
                  _my_next=_mn_next,
                  _my_prev=_mn_prev,
                  _gc_next=_mx_next,
                  _gc_prev=_mx_prev,
                  _next_player=_min_next_player,
                  _term=_term_eval,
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
            # Pre-bound terminal eval reuses already-computed _p1/_p2
            # sums -- saves the 12-add recomputation. Eval is always
            # from max_player's POV so same _term as max_value [B].
            return _term(board, _p1, _p2)
        value = _INF
        next_depth = depth + 1
        actions = _get_valid_moves(board)
        # [C] Deep ordered.
        if next_depth + 1 < _max_depth and len(actions) > 1:
            scored = []
            for action in actions:
                new_board, _np = _apply_move(board, action)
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
                new_board, next_player = _apply_move(board, action)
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
                    pos = _my_next[pos]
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
                            gc_pos = _gc_next[gc_pos]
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
                            gc_pos = _gc_prev[gc_pos]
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
                    pos = _my_prev[pos]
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
                new_board, next_player = _apply_move(board, action)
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
        for action in _mx_valid(board):
            new_board, _np = _mx_apply(board, action)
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
        for action in _mx_valid(board):
            new_board, _np = _mx_apply(board, action)
            child_value = min_value(new_board, _root_next, 1, alpha, beta)
            if child_value > value:
                value = child_value
                best_action = action
            if value > alpha:
                alpha = value
    return best_action
