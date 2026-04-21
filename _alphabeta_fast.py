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

Why the sow/capture/undo code is duplicated and not extracted into a shared
helper: we tried. An evo experiment factored the inline sow+capture+undo
blocks (in max_value's [D]/[F] and min_value's [F]) into a shared function
and measured a consistent d10/100g regression -- at millions of calls per
benchmark, the call frame overhead ate the readability win. The duplication
is load-bearing; don't clean it up without re-measuring.
"""

import math

# `evaluate` is imported only as the identity reference used by
# `_bind_eval` to decide whether to swap in the specialized inline fast
# eval. The hot path never calls it: get_valid_moves / apply_move /
# is_game_over are re-implemented inline in the helpers (see the module
# docstring for why).
from logic import evaluate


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
# Each side's geometry bundled as a tuple so the setup block can unpack
# it in one line. Picked once at `alphabeta_player` entry.
#
# Tuple layout (see logic.py for the full board layout):
#   (pits_start, pits_end, mancala)
#
#   pits_start .. pits_end  -- inclusive pit indices belonging to the player
#   mancala                 -- that player's mancala index
#
# Note: opp_mancala is NOT in this tuple -- the sow loops use the
# precomputed _NEXT_P1 / _NEXT_P2 lookup tables (which fold the
# opp_mancala skip into a single indexed read), so the index itself is
# never needed at runtime inside the helpers.
#
# Note: opp_pits_end also isn't here, because the helpers bind both
# sides' geometry ("my" + "grandchild") and `opp_pits_end == gc_pits_end`
# from the outer helper's frame -- we just use `_gc_pits_end` at capture
# sites and avoid the duplicate binding.
_PLAYER_GEOMETRY = {
    1: (0, 5, 6),
    2: (7, 12, 13),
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

# Per-side helpers/tables bundled as a tuple, parallel to _PLAYER_GEOMETRY:
#   (apply_move_list, valid_moves, NEXT_sow_table, PREV_sow_table)
# max_value always moves as max_player; min_value always moves as the
# opponent. Binding the right specialization once at call entry avoids
# the `if player == 1` branch per node; the list-returning apply
# variants skip `tuple(b)` per child (see `_apply_move_list_pN`).
_PLAYER_SIDE_TABLES = {
    1: (_apply_move_list_p1, _valid_moves_p1, _NEXT_P1, _PREV_P1),
    2: (_apply_move_list_p2, _valid_moves_p2, _NEXT_P2, _PREV_P2),
}


def _bind_eval(eval_fn, max_player):
    """Return ``(fast_eval, term_eval)`` bound for this call.

    `fast_eval(board)` is 1-arg: either the specialized inline variant
    (when `eval_fn is logic.evaluate`) or a thin shim that locks
    `max_player` into a custom eval_fn.

    `term_eval(board, p1_sum, p2_sum)` is the [B] terminal-eval helper.
    It reuses pre-computed pit sums from the caller so terminal evaluation
    skips the 12-add recomputation inside `fast_eval`. One extra Python
    call per [B] hit, but 12 fewer adds. For custom eval_fn it just
    delegates to `fast_eval(board)`.
    """
    if eval_fn is evaluate:
        if max_player == 1:
            fast_eval = _fast_eval_p1
            def term_eval(b, p1, p2):
                return (b[6] + p1) - (b[13] + p2)
        else:
            fast_eval = _fast_eval_p2
            def term_eval(b, p1, p2):
                return (b[13] + p2) - (b[6] + p1)
    else:
        _orig = eval_fn
        _mp = max_player
        def fast_eval(board, _orig=_orig, _mp=_mp):
            return _orig(board, _mp)
        def term_eval(b, p1, p2, _fe=fast_eval):
            return _fe(b)
    return fast_eval, term_eval


def alphabeta_player(board, player, max_depth, eval_fn=evaluate):
    """Return the best move for `player` via alpha-beta minimax to
    `max_depth` plies. The returned move has the same minimax value a
    textbook alpha-beta would return at the same depth; only the
    runtime is optimized. (Move ordering may tie-break to a different
    member of the tied-optimal set than natural-order minimax; this is
    semantically equivalent -- see the `minimax_equivalence` gate in
    `.evo/project.md` for how the project treats this.)

    Preconditions:
      - ``player`` must be 1 or 2 (the whole `logic.py` contract).
      - ``max_depth`` must be >= 1.
      - ``eval_fn`` must accept ``(board, max_player)`` where ``board``
        is a 14-element sequence (any `__getitem__`-supporting type,
        e.g. tuple or list). The inline branches pass a mutable `list`
        to ``eval_fn``, so a custom eval that mutates its argument will
        corrupt the search.

    See the module docstring for the dispatch structure and
    specialization strategy. `logic.py` is the source of truth for game
    rules; primitives are re-implemented inline in the hot helpers and
    must stay in sync.
    """
    # ----- Setup (cold path; runs once per call) --------------------------
    max_player = player
    INF = math.inf
    NEG_INF = -INF

    # [A/B] Eval bindings -- specialized fast_eval + reuse-sums term_eval.
    _fast_eval, _term_eval = _bind_eval(eval_fn, max_player)

    # Per-side helpers/tables (apply_move, valid-moves, sow-step lookups).
    # Tuple layout is documented at _PLAYER_SIDE_TABLES.
    _mx_apply, _mx_valid, _mx_next, _mx_prev = _PLAYER_SIDE_TABLES[max_player]
    _mn_apply, _mn_valid, _mn_next, _mn_prev = _PLAYER_SIDE_TABLES[3 - max_player]

    # Per-side geometry. "_mx_" is the side that `max_value` acts as;
    # "_mn_" is the side that `min_value` acts as. Each helper sees its
    # own side as "my" and its opponent's side as "grandchild" (the
    # grandchild layer's mover is the opponent). Tuple layout is
    # documented at _PLAYER_GEOMETRY.
    _mx_pits_start, _mx_pits_end, _mx_mancala = _PLAYER_GEOMETRY[max_player]
    _mn_pits_start, _mn_pits_end, _mn_mancala = _PLAYER_GEOMETRY[3 - max_player]

    # ----- Hot helpers ----------------------------------------------------
    # Every eval site calls `_fast_eval(board)`. When eval_fn is the default
    # `logic.evaluate`, that's the specialized 1-arg `_fast_eval_p{1,2}`
    # -- a direct function call with no extra wrapping. For custom eval_fn
    # it's the thin shim bound above. Same helper bodies serve both paths.
    def max_value(board, depth, alpha, beta,
                  _get_valid_moves=_mx_valid,
                  _apply_move=_mx_apply,
                  _max_depth=max_depth,
                  _NEG_INF=NEG_INF,
                  _INF=INF,
                  _fast_eval=_fast_eval,
                  _my_pits_start=_mx_pits_start,
                  _my_pits_end=_mx_pits_end,
                  _my_mancala=_mx_mancala,
                  _gc_pits_start=_mn_pits_start,
                  _gc_pits_end=_mn_pits_end,
                  _gc_mancala=_mn_mancala,
                  _my_next=_mx_next,
                  _my_prev=_mx_prev,
                  _gc_next=_mn_next,
                  _gc_prev=_mn_prev,
                  _term=_term_eval,
                  _min_value=None):
        """MAX-side helper. Dispatches on how close `depth` is to
        `max_depth` through branches [A]..[G] (see module docstring).
        Every eval site goes through `_fast_eval(board)` -- either the
        specialized 1-arg default variant or a shim for a custom eval_fn,
        both bound during `alphabeta_player` setup.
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
        # [C] Deep ordered: we're at least 3 plies from the leaves, so
        # evaluate each child once for ordering and recurse normally.
        if next_depth + 2 < _max_depth and len(actions) > 1:
            scored = []
            for action in actions:
                new_board, _ = _apply_move(board, action)
                scored.append((_fast_eval(new_board), new_board))
            scored.sort(key=_first, reverse=True)
            for _score, new_board in scored:
                child = _min_value(new_board, next_depth, alpha, beta)
                if child > value:
                    if child >= beta:
                        return child
                    value = child
                    if child > alpha:
                        alpha = child
        # [D] GGP (great-grandparent) ordered: one-ply-deeper than [F],
        # so we inline TWO layers (grandchild + great-grandchild) per
        # ordered child. Structure per ordered `new_board`:
        #   terminal? eval : inline-min-layer { inline-max-leaf-layer }
        # Three nested alpha-beta cutoffs fire here:
        #   * outer max (this node)    on `child >= beta`
        #   * inner min (grandchild)   on `gc_child <= alpha`
        #   * innermost max (ggc leaf) on `leaf_val >= sub_beta`
        elif next_depth + 2 == _max_depth and len(actions) > 1:
            scored = []
            for action in actions:
                new_board, _ = _apply_move(board, action)
                scored.append((_fast_eval(new_board), new_board))
            scored.sort(key=_first, reverse=True)
            for _score, new_board in scored:
                mp1 = new_board[0] + new_board[1] + new_board[2] + new_board[3] + new_board[4] + new_board[5]
                mp2 = new_board[7] + new_board[8] + new_board[9] + new_board[10] + new_board[11] + new_board[12]
                if mp1 == 0 or mp2 == 0:
                    # Terminal: reuse the pit sums we just computed, same
                    # pattern as [B] -- skips the 12-add re-walk in _fast_eval.
                    child = _term(new_board, mp1, mp2)
                else:
                    buf = list(new_board)
                    sub_value = _INF
                    sub_beta = beta
                    for gc_pit in range(1, 7):
                        gc_board_pos = _gc_pits_start + gc_pit - 1
                        gc_stones = buf[gc_board_pos]
                        if gc_stones == 0:
                            continue
                        # --- grandchild sow ---
                        buf[gc_board_pos] = 0
                        gc_pos = gc_board_pos
                        gc_rem = gc_stones
                        while gc_rem > 0:
                            gc_pos = _gc_next[gc_pos]
                            buf[gc_pos] += 1
                            gc_rem -= 1
                        # --- grandchild capture ---
                        gc_captured = False
                        gc_opposite_pos = -1
                        gc_opponent_stones = 0
                        if _gc_pits_start <= gc_pos <= _gc_pits_end and buf[gc_pos] == 1:
                            gc_opposite_pos = _my_pits_end - (gc_pos - _gc_pits_start)
                            gc_opponent_stones = buf[gc_opposite_pos]
                            if gc_opponent_stones > 0:
                                buf[_gc_mancala] += 1 + gc_opponent_stones
                                buf[gc_pos] = 0
                                buf[gc_opposite_pos] = 0
                                gc_captured = True

                        # --- inline ggc max-leaf-layer or terminal eval ---
                        gcp1 = buf[0] + buf[1] + buf[2] + buf[3] + buf[4] + buf[5]
                        gcp2 = buf[7] + buf[8] + buf[9] + buf[10] + buf[11] + buf[12]
                        if gcp1 == 0 or gcp2 == 0:
                            gc_child = _term(buf, gcp1, gcp2)
                        else:
                            gg_value = _NEG_INF
                            for ggc_pit in range(1, 7):
                                ggc_board_pos = _my_pits_start + ggc_pit - 1
                                ggc_stones = buf[ggc_board_pos]
                                if ggc_stones == 0:
                                    continue
                                # --- ggc sow ---
                                buf[ggc_board_pos] = 0
                                ggc_pos = ggc_board_pos
                                ggc_rem = ggc_stones
                                while ggc_rem > 0:
                                    ggc_pos = _my_next[ggc_pos]
                                    buf[ggc_pos] += 1
                                    ggc_rem -= 1
                                # --- ggc capture ---
                                ggc_captured = False
                                ggc_opposite_pos = -1
                                ggc_opponent_stones = 0
                                if _my_pits_start <= ggc_pos <= _my_pits_end and buf[ggc_pos] == 1:
                                    ggc_opposite_pos = _gc_pits_end - (ggc_pos - _my_pits_start)
                                    ggc_opponent_stones = buf[ggc_opposite_pos]
                                    if ggc_opponent_stones > 0:
                                        buf[_my_mancala] += 1 + ggc_opponent_stones
                                        buf[ggc_pos] = 0
                                        buf[ggc_opposite_pos] = 0
                                        ggc_captured = True

                                # --- ggc leaf eval ---
                                leaf_val = _fast_eval(buf)

                                # --- ggc unsow-capture + unsow ---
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

                                # --- alpha-beta merge (innermost max) ---
                                if leaf_val > gg_value:
                                    if leaf_val >= sub_beta:
                                        gg_value = leaf_val
                                        break
                                    gg_value = leaf_val
                            gc_child = gg_value

                        # --- grandchild unsow-capture + unsow ---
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

                        # --- alpha-beta merge (inner min) ---
                        if gc_child < sub_value:
                            if gc_child <= alpha:
                                sub_value = gc_child
                                break
                            sub_value = gc_child
                            if gc_child < sub_beta:
                                sub_beta = gc_child
                    child = sub_value

                # --- alpha-beta merge (outer max) ---
                if child > value:
                    if child >= beta:
                        return child
                    value = child
                    if child > alpha:
                        alpha = child
        # [E] Leaf-parent fallback: children are leaves. Mostly dead
        # during the d7 benchmark (GGP-ordered catches the len>1 case);
        # alive at low-depth correctness gates.
        elif next_depth >= _max_depth:
            for action in actions:
                new_board, _ = _apply_move(board, action)
                child = _min_value(new_board, next_depth, alpha, beta)
                if child > value:
                    if child >= beta:
                        return child
                    value = child
                    if child > alpha:
                        alpha = child
        # [F] Grandparent inline (no outer ordering): one ply from the
        # leaves, len<=1 or ordering skipped. Inline the grandchild
        # layer directly on `buf` via make/unmake. Structure per outer
        # `pit`: sow -> capture -> (terminal? eval : inline min-ply) ->
        # unsow-capture -> unsow -> alpha-beta merge into `value`.
        elif next_depth + 1 >= _max_depth:
            buf = list(board)
            for pit in range(1, 7):
                board_pos = _my_pits_start + pit - 1
                stones = buf[board_pos]
                if stones == 0:
                    continue
                # --- outer sow ---
                buf[board_pos] = 0
                pos = board_pos
                rem = stones
                while rem > 0:
                    pos = _my_next[pos]
                    buf[pos] += 1
                    rem -= 1
                # --- outer capture (may be no-op) ---
                captured = False
                opposite_pos = -1
                opponent_stones = 0
                if _my_pits_start <= pos <= _my_pits_end and buf[pos] == 1:
                    opposite_pos = _gc_pits_end - (pos - _my_pits_start)
                    opponent_stones = buf[opposite_pos]
                    if opponent_stones > 0:
                        buf[_my_mancala] += 1 + opponent_stones
                        buf[pos] = 0
                        buf[opposite_pos] = 0
                        captured = True

                # --- inline min-ply (grandchild layer) or terminal eval ---
                p1_sum = buf[0] + buf[1] + buf[2] + buf[3] + buf[4] + buf[5]
                p2_sum = buf[7] + buf[8] + buf[9] + buf[10] + buf[11] + buf[12]
                if p1_sum == 0 or p2_sum == 0:
                    child = _term(buf, p1_sum, p2_sum)
                else:
                    sub_value = _INF
                    for gc_pit in range(1, 7):
                        gc_board_pos = _gc_pits_start + gc_pit - 1
                        gc_stones = buf[gc_board_pos]
                        if gc_stones == 0:
                            continue
                        # --- grandchild sow ---
                        buf[gc_board_pos] = 0
                        gc_pos = gc_board_pos
                        gc_rem = gc_stones
                        while gc_rem > 0:
                            gc_pos = _gc_next[gc_pos]
                            buf[gc_pos] += 1
                            gc_rem -= 1
                        # --- grandchild capture ---
                        gc_captured = False
                        gc_opposite_pos = -1
                        gc_opponent_stones = 0
                        if _gc_pits_start <= gc_pos <= _gc_pits_end and buf[gc_pos] == 1:
                            gc_opposite_pos = _my_pits_end - (gc_pos - _gc_pits_start)
                            gc_opponent_stones = buf[gc_opposite_pos]
                            if gc_opponent_stones > 0:
                                buf[_gc_mancala] += 1 + gc_opponent_stones
                                buf[gc_pos] = 0
                                buf[gc_opposite_pos] = 0
                                gc_captured = True
                        # --- grandchild leaf eval ---
                        gc_val = _fast_eval(buf)
                        # --- grandchild unsow-capture + unsow ---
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
                        # --- alpha-beta merge (min side) ---
                        if gc_val < sub_value:
                            if gc_val <= alpha:
                                sub_value = gc_val
                                break
                            sub_value = gc_val
                    child = sub_value

                # --- outer unsow-capture + unsow ---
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

                # --- alpha-beta merge (max side) ---
                if child > value:
                    if child >= beta:
                        return child
                    value = child
                    if child > alpha:
                        alpha = child
        # [G] Fallback: len(actions) == 1, not a leaf-parent or grandparent case.
        else:
            for action in actions:
                new_board, _ = _apply_move(board, action)
                child = _min_value(new_board, next_depth, alpha, beta)
                if child > value:
                    if child >= beta:
                        return child
                    value = child
                    if child > alpha:
                        alpha = child
        return value

    def min_value(board, depth, alpha, beta,
                  _get_valid_moves=_mn_valid,
                  _apply_move=_mn_apply,
                  _max_depth=max_depth,
                  _INF=INF,
                  _NEG_INF=NEG_INF,
                  _fast_eval=_fast_eval,
                  _my_pits_start=_mn_pits_start,
                  _my_pits_end=_mn_pits_end,
                  _my_mancala=_mn_mancala,
                  _gc_pits_start=_mx_pits_start,
                  _gc_pits_end=_mx_pits_end,
                  _gc_mancala=_mx_mancala,
                  _my_next=_mn_next,
                  _my_prev=_mn_prev,
                  _gc_next=_mx_next,
                  _gc_prev=_mx_prev,
                  _term=_term_eval,
                  _max_value=None):
        """MIN-side helper. Mirror of `max_value` with cutoff sense
        flipped. No [D] GGP-ordered branch: due to min/max alternation,
        min-side calls pass through max-side's [D] branch at the
        relevant depths, so duplicating it here would be dead code on
        the d7 benchmark.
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
        # [C] Deep ordered: we're at least 2 plies from the leaves,
        # so evaluate each child once for ordering and recurse normally.
        if next_depth + 1 < _max_depth and len(actions) > 1:
            scored = []
            for action in actions:
                new_board, _ = _apply_move(board, action)
                scored.append((_fast_eval(new_board), new_board))
            scored.sort(key=_first)
            for _score, new_board in scored:
                child = _max_value(new_board, next_depth, alpha, beta)
                if child < value:
                    if child <= alpha:
                        return child
                    value = child
                    if child < beta:
                        beta = child
        # [E] Leaf-parent fallback: children are leaves.
        elif next_depth >= _max_depth:
            for action in actions:
                new_board, _ = _apply_move(board, action)
                child = _max_value(new_board, next_depth, alpha, beta)
                if child < value:
                    if child <= alpha:
                        return child
                    value = child
                    if child < beta:
                        beta = child
        # [F] Grandparent inline: mirror of MAX [F]; see that docstring.
        # Inner cutoff is `>= beta` (max side, from grandchild's POV) and
        # outer cutoff is `<= alpha` (min side from this node's POV).
        elif next_depth + 1 >= _max_depth:
            buf = list(board)
            for pit in range(1, 7):
                board_pos = _my_pits_start + pit - 1
                stones = buf[board_pos]
                if stones == 0:
                    continue
                # --- outer sow ---
                buf[board_pos] = 0
                pos = board_pos
                rem = stones
                while rem > 0:
                    pos = _my_next[pos]
                    buf[pos] += 1
                    rem -= 1
                # --- outer capture (may be no-op) ---
                captured = False
                opposite_pos = -1
                opponent_stones = 0
                if _my_pits_start <= pos <= _my_pits_end and buf[pos] == 1:
                    opposite_pos = _gc_pits_end - (pos - _my_pits_start)
                    opponent_stones = buf[opposite_pos]
                    if opponent_stones > 0:
                        buf[_my_mancala] += 1 + opponent_stones
                        buf[pos] = 0
                        buf[opposite_pos] = 0
                        captured = True

                # --- inline max-ply (grandchild layer) or terminal eval ---
                p1_sum = buf[0] + buf[1] + buf[2] + buf[3] + buf[4] + buf[5]
                p2_sum = buf[7] + buf[8] + buf[9] + buf[10] + buf[11] + buf[12]
                if p1_sum == 0 or p2_sum == 0:
                    child = _term(buf, p1_sum, p2_sum)
                else:
                    sub_value = _NEG_INF
                    for gc_pit in range(1, 7):
                        gc_board_pos = _gc_pits_start + gc_pit - 1
                        gc_stones = buf[gc_board_pos]
                        if gc_stones == 0:
                            continue
                        # --- grandchild sow ---
                        buf[gc_board_pos] = 0
                        gc_pos = gc_board_pos
                        gc_rem = gc_stones
                        while gc_rem > 0:
                            gc_pos = _gc_next[gc_pos]
                            buf[gc_pos] += 1
                            gc_rem -= 1
                        # --- grandchild capture ---
                        gc_captured = False
                        gc_opposite_pos = -1
                        gc_opponent_stones = 0
                        if _gc_pits_start <= gc_pos <= _gc_pits_end and buf[gc_pos] == 1:
                            gc_opposite_pos = _my_pits_end - (gc_pos - _gc_pits_start)
                            gc_opponent_stones = buf[gc_opposite_pos]
                            if gc_opponent_stones > 0:
                                buf[_gc_mancala] += 1 + gc_opponent_stones
                                buf[gc_pos] = 0
                                buf[gc_opposite_pos] = 0
                                gc_captured = True
                        # --- grandchild leaf eval ---
                        gc_val = _fast_eval(buf)
                        # --- grandchild unsow-capture + unsow ---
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
                        # --- alpha-beta merge (max side) ---
                        if gc_val > sub_value:
                            if gc_val >= beta:
                                sub_value = gc_val
                                break
                            sub_value = gc_val
                    child = sub_value

                # --- outer unsow-capture + unsow ---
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

                # --- alpha-beta merge (min side) ---
                if child < value:
                    if child <= alpha:
                        return child
                    value = child
                    if child < beta:
                        beta = child
        # [G] Fallback.
        else:
            for action in actions:
                new_board, _ = _apply_move(board, action)
                child = _max_value(new_board, next_depth, alpha, beta)
                if child < value:
                    if child <= alpha:
                        return child
                    value = child
                    if child < beta:
                        beta = child
        return value

    # Patch mutual recursion via `__defaults__`: each helper's LAST
    # default parameter is the other helper, currently set to None.
    # Setting it here (rather than via a closure lookup or module-level
    # var) keeps the cross-reference as a LOAD_FAST from the default
    # slot inside the hot loops.
    #
    # WARNING: this assumes `_min_value` / `_max_value` is the last
    # kwarg in each helper's signature. If that order is ever changed,
    # the slice below patches the wrong slot and mutual calls silently
    # pick up `None` -> TypeError on first recursion.
    assert max_value.__defaults__[-1] is None, (
        "max_value's last default must be `_min_value=None` for the "
        "__defaults__ patch below to hit the correct slot."
    )
    assert min_value.__defaults__[-1] is None, (
        "min_value's last default must be `_max_value=None` for the "
        "__defaults__ patch below to hit the correct slot."
    )
    max_value.__defaults__ = max_value.__defaults__[:-1] + (min_value,)
    min_value.__defaults__ = min_value.__defaults__[:-1] + (max_value,)

    # ----- Root loop -----------------------------------------------------
    # Pick the child with the highest `min_value(...)` value. We order
    # children by eval_fn (same pattern as [C] in the helpers) so a
    # tighter alpha propagates through the whole subtree -- the root is
    # called once per AI move, so ordering overhead is paid rarely.
    # `best_action` is chosen by strict `>`, matching textbook alpha-beta
    # (first best on ties in visit order).
    value = NEG_INF
    alpha = NEG_INF
    beta = INF
    best_action = None
    scored = []
    for action in _mx_valid(board):
        new_board, _ = _mx_apply(board, action)
        scored.append((_fast_eval(new_board), action, new_board))
    scored.sort(key=_first, reverse=True)
    for _score, action, new_board in scored:
        child_value = min_value(new_board, 1, alpha, beta)
        if child_value > value:
            value = child_value
            best_action = action
        if value > alpha:
            alpha = value
    return best_action
