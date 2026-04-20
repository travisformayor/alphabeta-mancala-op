"""
Game runner for Mancala project

Flags:
  --p1, --p2: random, minimax, alphabeta
  --depth: int
  --games: int
  --seed (default = 1): int
  --alt-eval: use the custom utility function instead of the default
  --parallel: run via tournament.run_tournament (multiprocessing across
              games). Only valid for p1=random, p2=alphabeta, default
              eval -- it's the v2-optimized path. Seeds used are
              [seed, seed+1, ..., seed+games-1].

Examples:
  python3 run_games.py --p1 random --p2 minimax --depth 2 --games 1 --seed 5
  python3 run_games.py --p1 random --p2 alphabeta --depth 10 --games 100
  python3 run_games.py --p1 random --p2 alphabeta --depth 5 --games 100 --alt-eval
  python3 run_games.py --p1 random --p2 alphabeta --depth 10 --games 100 --parallel
"""

import random
import sys
import time

from logic import (
    initial_board,
    apply_move,
    is_game_over,
    final_score,
    evaluate,
    evaluate_total,
)
from players import (
    random_player, 
    minimax_player, 
    alphabeta_player
)


_VALUE_ARGS = {"p1", "p2", "depth", "games", "seed"}
_BOOL_ARGS = {"alt-eval", "parallel"}
_KNOWN = _VALUE_ARGS | _BOOL_ARGS


def parse_args(argv):
    args = {"seed": 1, "alt_eval": False, "parallel": False}
    i = 0
    while i < len(argv):
        flag = argv[i].lstrip("-")
        if flag not in _KNOWN:
            known_list = ", ".join(f"--{f}" for f in sorted(_KNOWN))
            sys.exit(f"unknown arg: {argv[i]}\nknown args: {known_list}")
        key = flag.replace("-", "_")
        if flag in _BOOL_ARGS:
            args[key] = True
            i += 1
        else:
            if i + 1 >= len(argv):
                sys.exit(f"{argv[i]} requires a value")
            val = argv[i + 1]
            if key in ("depth", "games", "seed"):
                val = int(val)
            args[key] = val
            i += 2
    return args


def get_move(board, player, player_type, depth, eval_fn):
    start = time.perf_counter()
    if player_type == "random":
        pit = random_player(board, player)
    elif player_type == "minimax":
        pit = minimax_player(board, player, depth, eval_fn)
    elif player_type == "alphabeta":
        pit = alphabeta_player(board, player, depth, eval_fn)
    elapsed = time.perf_counter() - start
    return pit, elapsed


def play_game(p1_type, p2_type, depth, eval_fn=None):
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

    print(f"{p1_type} vs. {p2_type}, {num_games} games, depth {depth}")

    p1_wins = 0
    p2_wins = 0
    ties = 0
    total_turns = 0
    total_time = 0.0
    p1_score_sum = 0
    p2_score_sum = 0
    ai_move_times = []
    eval_fn = evaluate_total if alt_eval else evaluate

    random.seed(seed)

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

    avg_turns = total_turns / num_games
    avg_p1_score = p1_score_sum / num_games
    avg_p2_score = p2_score_sum / num_games

    print(f"\nResults:")
    print(f"P1 ({p1_type}) wins:    {p1_wins} ({p1_wins}%)")
    print(f"P2 ({p2_type}) wins: {p2_wins} ({p2_wins}%)")
    print(f"Ties:                {ties} ({ties}%)")
    print(f"Avg turns/game:      {avg_turns:.1f}")
    print(f"Avg P1 score:        {avg_p1_score:.1f}")
    print(f"Avg P2 score:        {avg_p2_score:.1f}")
    if ai_move_times:
        avg_ai_time = sum(ai_move_times) / len(ai_move_times)
        print(f"Avg AI move time:    {avg_ai_time:.4f}s")
        print(f"Max AI move time:    {max(ai_move_times):.4f}s")
    print(f"Total time:          {total_time:.1f}s")


def play_games_parallel(depth, num_games, seed):
    """Route through tournament.run_tournament (multiprocessing)."""
    from tournament import run_tournament

    print(f"random vs. alphabeta, {num_games} games, depth {depth} (parallel)")

    seeds = [seed + i for i in range(num_games)]
    r = run_tournament(depth, seeds)

    p1_wins = sum(1 for w in r["winners"] if w == 1)
    p2_wins = sum(1 for w in r["winners"] if w == 2)
    ties = sum(1 for w in r["winners"] if w == 0)
    avg_turns = sum(r["turns"]) / num_games
    avg_p1_score = sum(r["p1_scores"]) / num_games
    avg_p2_score = sum(r["p2_scores"]) / num_games

    print(f"\nResults:")
    print(f"P1 (random) wins:    {p1_wins} ({p1_wins * 100 // num_games}%)")
    print(f"P2 (alphabeta) wins: {p2_wins} ({p2_wins * 100 // num_games}%)")
    print(f"Ties:                {ties} ({ties * 100 // num_games}%)")
    print(f"Avg turns/game:      {avg_turns:.1f}")
    print(f"Avg P1 score:        {avg_p1_score:.1f}")
    print(f"Avg P2 score:        {avg_p2_score:.1f}")
    print(f"Total time:          {r['wall_time_s']:.1f}s")


def main():
    args = parse_args(sys.argv[1:])
    if args["parallel"]:
        if args["p1"] != "random" or args["p2"] != "alphabeta":
            sys.exit("--parallel requires --p1 random --p2 alphabeta "
                     "(tournament.run_tournament is hardcoded for that shape)")
        if args["alt_eval"]:
            sys.exit("--parallel does not support --alt-eval "
                     "(tournament.run_tournament uses the default rubric evaluate)")
        play_games_parallel(args["depth"], args["games"], args["seed"])
    else:
        play_games(args["p1"], args["p2"], args["depth"], args["games"], args["seed"], args["alt_eval"])

main()
