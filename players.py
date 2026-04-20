"""
Public player API for Mancala.

Re-exports the optimized alpha-beta player from ``_alphabeta_fast.py``.
That module holds the heavily-specialized implementation; this file is
the single-name public seam callers import through.

Public API:

    alphabeta_player(board, player, max_depth, eval_fn=evaluate) -> pit

See ``_alphabeta_fast.py``'s module docstring for the implementation
architecture.
"""

from _alphabeta_fast import alphabeta_player

__all__ = ["alphabeta_player"]
