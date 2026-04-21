# Mancala AlphaBeta Optimization

The result of running multiple optimization and review loops with [evo](https://github.com/evo-hq/evo) and Claude Code to speed up an alpha-beta Mancala AI. **100 games at 10-ply search: Original baseline of ~3.7 minutes was reduced to ~3 seconds.**

## Run it

```
python3 run_games.py --p1 random --p2 alphabeta --depth 10 --games 100

Results:
P1 (random) wins:    0 (0%)
P2 (alphabeta) wins: 100 (100%)
Ties:                0 (0%)
Avg turns/game:      30.2
Avg P1 score:        11.8
Avg P2 score:        36.2
Total time:          3.0s
```

## Optimization Passes

**v1** — speed up one `alphabeta_player(board, player, depth)` call. 30 games at depth 7, serial. Baseline 4.21 s → best 0.60 s, **7.1× speedup**.

**v2** — speed up `run_tournament(10, seeds=1..100)`. 100 games at depth 10 with parallelism and caching in scope. Baseline 22.83 s → best 2.90 s, **7.9× speedup**. Combined with v1, total Mancala AI speedup on the 100-game d10 workload from class-submission baseline is roughly 75× (original ~219 s per the class report → current 2.9 s).

<p align="center">
  <img src="img/v1_tree_progression.png" width="49%" alt="v1 optimization tree" />
  <img src="img/v2_tree_progression.png" width="49%" alt="v2 optimization tree" />
</p>

*Left: all 57 scored experiments in v1 by creation order. Right: all 41 scored experiments in v2. Blue = committed (improved best-so-far), grey X = discarded, red line = running best. The greys are the "discarded during runs" list below — plausible ideas that regressed when measured.*

## Optimizations Kept

- **Multiprocessing across games** — `multiprocessing.Pool` with fork context, `cpu_count` workers, `starmap`, `chunksize=1`. The 100 games are independent; fanning them across cores is the single biggest lever (~4.3× on its own in v2, from exp_0001).
- **Alpha-beta move ordering** — at internal nodes, pre-expand children, score each with `eval_fn`, sort so the likely-best child goes first. Tightens cutoffs immediately (~2.2× on its own in v1).
- **Leaf-parent inline eval + `_fast_eval` specialization** — when the next recursion would just hit the base case, skip the frame push and evaluate inline via specialized 1-arg `_fast_eval_p{1,2}` (mancala-diff, no `is_game_over` call, no generator sums). ~30% in v1.
- **Cross-game opening-book preseed** — before dispatching games, parallel-BFS the first three plies of AI-on-move positions and precompute each one's alpha-beta response via the pool. Every worker starts each game with those answers cached; redundant early-game searches collapse. ~20–25% in v2.
- **Grandparent / great-grandparent inlining** — at `depth == max_depth − 2` and `− 3`, collapse nested frames into one body, carry alpha/beta through the nesting by hand, keep ordering at the outermost layer. ~10% in v1, ~8% in v2.
- **Sow-direction and valid-moves lookup tables** — `_NEXT_P1` / `_NEXT_P2` / `_PREV_P1` / `_PREV_P2` replace per-stone conditional advance chains with one indexed read; unrolled `_valid_moves_p{1,2}` drops the `get_valid_moves` call and its loop. ~30% on the combined parallel trunk.
- **`is_game_over` fold via direct pit-sum** — replace the function call with a straight-line 12-term sum, reused as the return when the game is over. ~10% in v1.
- **Hoist player geometry to default args** — `_PLAYER_GEOMETRY` tuple bound at alpha-beta-player entry + `__defaults__` patch for mutual recursion. Eliminates the `if current_player == 1` setup block from every hot branch. ~2–3% incremental.
- **Eval-function specialization via two helper pairs** — define `max_value` / `min_value` twice inside `alphabeta_player`, one pair with `_eval_is_default` constant-folded, one for custom eval, dispatch at entry. ~1–2%.
- **Inline terminal eval via pre-bound `_term_eval`** — one closure, selected at setup, computes the terminal mancala-diff from the already-computed `_p1` / `_p2` sums in scope. ~1% in v2.
- **Tuple-shrink and shared sort buffer** — drop `next_player` from scored tuples at deep ordered branches (it's constant); reuse a pre-allocated buffer via `buf[:] = new_board` inside the ggp branch. Sub-percent each; cumulative.

## Removed Optimizations on Review

Post-optimize reviews (and user rulings on letter-vs-intent questions) pulled these out:

- **Module-import precompute of game answers** (`exp_0046` in v2). Ran ~1.5 s of alpha-beta at `import tournament` time, *before* `benchmark.py` started the clock. Scored 2.09 s best-in-run — ruled a cheat because real work was being done outside the timer. Exp_0049 fixed the harness by deferring `import tournament` into the timed region so no such trick could escape the clock again.
- **Pool pre-warm at module import** (`exp_0036`). Spawned worker processes at import so fork cost wouldn't count. Same structural category as exp_0046 — real cost moved outside the timer, even though it was infrastructure rather than game answers.
- **`_SEED_TURNS_D10` LPT scheduling table**. A 100-entry hardcoded dict of empirical turn counts keyed on the benchmark seeds `1..100`, used to dispatch longest-games-first. Stealth benchmark-specialization. Dropped; `Pool.starmap(chunksize=1)` self-balances task-by-task and the measured cost of removing LPT was ~0–3%.
- **Module-level persistent pool reused across calls**. A lazily-started `_POOL` global was kept across `run_tournament` calls via an `atexit` handler. In practice the CLI only calls `run_tournament` once, so the "amortize across calls" benefit was unrealized — it was dead code that also created an invisible coupling to "only call once." Simplified to `with _MP_CTX.Pool(...) as pool:` scoped inside `_run_parallel`, so fork cost is unambiguously inside the measured region.
- **Parallel driver as the only CLI path**. One cleanup pass stripped the CLI to only the random-vs-alphabeta d10 parallel tournament, removing `--p1`, `--p2`, `--alt-eval`. Reverted — the class-project baseline CLI needs to keep working. The parallel path now auto-selects when the args match; every other combo falls back to the serial driver.
- **Dead plumbing from earlier experiments**. The `current_player` parameter on helpers (written by every recursive call but never read once the `_NEXT_*` tables made it vestigial); `_opp_mancala` threaded through defaults for the same reason; the `_opp_pits_end` / `_gc_pits_end` doppelgänger (same value, two names).

## Optimizations Tried But Discarded

Approaches the optimizer chased and rolled back, with one-line reasons each:

- **Transposition table** (exact-only, bounds-based, depth-gated, instrumented — four variants). Measured 0.53% hit rate on this Mancala search at d7 — the tree is too shallow/wide for TT to pay for its probe overhead.
- **Principal variation search** (root-only, deeper, and full-recursion). After move-ordering + leaf-parent-inline was in place, PVS hit a floor around 0.74 s in v1 and regressed v2 too — with ordering already surfacing the best move first, the null-window re-search cost exceeded the pruning gain.
- **Inline `_fast_eval` at ordering-score sites**. Duplicating the inline eval at three ordering sites produced more bytecode bloat than the saved function frame; at call densities too low to amortize.
- **Pit-sum delta tracking** — three independent attempts to thread `(b, next_player, p1_sum, p2_sum)` back from `_apply_move_list` so children could skip re-summing. Every attempt regressed: extra tuple allocation and unpacking cost more than the 12 adds it saved.
- **Direct 3-nested great-grandparent branch without ordering**. Three layers inline as plain nested loops lost the move-ordering cutoffs the sorted branch was providing; slower than the 2-layer inline. Recovered by adding outer ordering back while keeping the middle+inner layers inline (exp_0051).
- **Factoring the sow/capture/unsow blocks into a shared helper**. Call-frame overhead across millions of calls ate the readability win. The duplication in `max_value`'s `[D]` and `[F]` / `min_value`'s `[F]` is load-bearing; documented in the module docstring so a future maintainer doesn't silently redo the failed experiment.
- **Specialized cheap-key ordering** (exp_0014). Use `board[my_mancala] − board[opp_mancala]` as a surrogate sort key, skipping the `is_game_over` check. Regressed — the game-over short-circuit was where most of the saved work came from.
- **Reduced worker count** (`cpu_count − 1`, leaving a core for OS scheduling). Lost more than it saved; full `cpu_count` won.
- **`ProcessPoolExecutor`** instead of `multiprocessing.Pool`. Substantially slower on this workload (~7.9 s vs ~4.9 s).
- **Pre-split seed ranges** (one submit per worker, each worker runs its stripe serially). Eliminates IPC but also load-balancing — a single long game in one worker pins the tail.
- **`bytearray` board representation**. Smaller memory but slower allocation and indexed arithmetic in CPython at this board size.
- **Split default-pair by `_is_p1_max`** — four helper pairs instead of two, with the player branch constant-folded. Bytecode grew faster than the branches saved.
- **Closure-scope shared buffer for ggp** (one allocation at alphabeta entry, shared via default arg). Indirection into a closure cell cost more than the saved allocation.

## File tree

```
run_games.py          CLI + serial driver (any --p1/--p2 combo) + parallel
                      tournament (auto-selected for random-vs-alphabeta
                      with default eval). 553 lines.
_alphabeta_fast.py    Optimized alphabeta_player. Move ordering,
                      leaf-parent / grandparent / great-grandparent
                      inlining, per-player sow-direction lookup tables,
                      inlined eval. Re-exported via players.py. 905 lines.
players.py            Public player API. random_player, minimax_player
                      (textbook, kept for CLI + as a semantic oracle),
                      alphabeta_player (re-exported from _alphabeta_fast).
                      84 lines.
logic.py              Pinned game rules. initial_board, apply_move,
                      is_game_over, get_valid_moves, final_score, evaluate,
                      evaluate_total. 134 lines.
img/                  Optimization-journey charts embedded in this README.
.evo/                 Archival metadata from both evo runs. Every
                      experiment's diff, outcome, per-game traces, and
                      annotations are preserved under
                      .evo/run_0000/experiments/ (v1, 66 experiments) and
                      .evo/run_0001/experiments/ (v2, 50). Worktrees were
                      removed after the final commit, so the research
                      record remains but the dashboard does not run.
.evo/project.md       Cross-run project notes, Goodhart ledger, rulings
                      on the "what's a cheat" question.
```
