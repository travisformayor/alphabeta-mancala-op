"""
Pure functions for Mancala game logic

Board is a 14-element tuple:
 - Player 1: pits 0-5, mancala 6
 - Player 2: pits 7-12, mancala 13
Pit choices are 1-6 for each player
"""

PITS_PER_PLAYER = 6
BOARD_SIZE = 14

P1_PIT_INDICES = (0, 1, 2, 3, 4, 5)
P1_MANCALA = 6
P2_PIT_INDICES = (7, 8, 9, 10, 11, 12)
P2_MANCALA = 13


def initial_board(stones_per_pit=4):
    board = [stones_per_pit] * BOARD_SIZE
    board[P1_MANCALA] = 0
    board[P2_MANCALA] = 0
    return tuple(board)


def get_pits(player):
    if player == 1:
        return P1_PIT_INDICES
    return P2_PIT_INDICES


def get_mancala(player):
    if player == 1:
        return P1_MANCALA
    return P2_MANCALA


def opponent(player):
    if player == 1:
        return 2
    return 1


def get_valid_moves(board, player):
    pits = get_pits(player)
    valid = []
    for i in range(PITS_PER_PLAYER):
        if board[pits[i]] > 0:
            valid.append(i + 1)
    return valid


def apply_move(board, player, pit):
    # Place stones counter-clockwise, skipping opponent's mancala.
    # Capture if last stone lands in empty pit on player's side.
    b = list(board)

    pits = get_pits(player)
    my_mancala = get_mancala(player)
    opp_mancala = get_mancala(opponent(player))
    my_pits_start = pits[0]
    my_pits_end = pits[-1]
    opp_pits_end = get_pits(opponent(player))[-1]

    board_pos = my_pits_start + pit - 1
    stones = b[board_pos]
    b[board_pos] = 0

    pos = board_pos
    while stones > 0:
        pos += 1
        if pos == opp_mancala:
            pos += 1
        if pos >= BOARD_SIZE:
            pos = 0
        b[pos] += 1
        stones -= 1

    # Capture if last stone landed a player's empty pit,
    # and the opponent's opposite pit has stones.
    on_my_side = my_pits_start <= pos <= my_pits_end
    if on_my_side and b[pos] == 1:
        pit_offset = pos - my_pits_start
        opposite_pos = opp_pits_end - pit_offset
        opponent_stones = b[opposite_pos]
        if opponent_stones > 0:
            b[my_mancala] += b[pos] + opponent_stones
            b[pos] = 0
            b[opposite_pos] = 0

    return (tuple(b), opponent(player))


def is_game_over(board):
    p1_stones = sum(board[i] for i in P1_PIT_INDICES)
    p2_stones = sum(board[i] for i in P2_PIT_INDICES)
    return p1_stones == 0 or p2_stones == 0


def final_score(board):
    # Sweep remaining pit stones into each player's mancala
    p1_pit_stones = sum(board[i] for i in P1_PIT_INDICES)
    p2_pit_stones = sum(board[i] for i in P2_PIT_INDICES)
    p1_score = board[P1_MANCALA] + p1_pit_stones
    p2_score = board[P2_MANCALA] + p2_pit_stones
    return (p1_score, p2_score)


def evaluate(board, max_player):
    # Rubric utility function: Compare player mancala scores
    if is_game_over(board):
        p1_score, p2_score = final_score(board)
        if max_player == 1:
            return p1_score - p2_score
        return p2_score - p1_score
    else:
        my_mancala = board[get_mancala(max_player)]
        opp_mancala = board[get_mancala(opponent(max_player))]
        return my_mancala - opp_mancala


def evaluate_total(board, max_player):
    # Custom utility function: Compare all stone, pit + mancala
    if is_game_over(board):
        p1_score, p2_score = final_score(board)
        if max_player == 1:
            return p1_score - p2_score
        return p2_score - p1_score
    else:
        my_pits = get_pits(max_player)
        opp_pits = get_pits(opponent(max_player))
        my_total = board[get_mancala(max_player)] + sum(board[i] for i in my_pits)
        opp_total = board[get_mancala(opponent(max_player))] + sum(board[i] for i in opp_pits)
        return my_total - opp_total
