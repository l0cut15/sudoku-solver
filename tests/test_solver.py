"""P1 unit tests for the backtracking solver."""
import time

import pytest

from app.solver import (
    PEERS,
    format_grid,
    is_solved,
    is_valid,
    parse_string,
    solve,
)

EASY = "53..7.... 6..195... .98....6. 8...6...3 4..8.3..1 7...2...6 .6....28. ...419..5 ....8..79"

# Classic Wikipedia example puzzle — full known solution.
EASY_SOLUTION = [
    [5, 3, 4, 6, 7, 8, 9, 1, 2],
    [6, 7, 2, 1, 9, 5, 3, 4, 8],
    [1, 9, 8, 3, 4, 2, 5, 6, 7],
    [8, 5, 9, 7, 6, 1, 4, 2, 3],
    [4, 2, 6, 8, 5, 3, 7, 9, 1],
    [7, 1, 3, 9, 2, 4, 8, 5, 6],
    [9, 6, 1, 5, 3, 7, 2, 8, 4],
    [2, 8, 7, 4, 1, 9, 6, 3, 5],
    [3, 4, 5, 2, 8, 6, 1, 7, 9],
]

# Norvig's "hardest" puzzle — known to defeat naive solvers quickly.
HARD = "4.....8.5.3..........7......2.....6.....8.4......1.......6.3.7.5..2.....1.4......"


def test_easy_matches_known_solution():
    result = solve(parse_string(EASY))
    assert result == EASY_SOLUTION


def test_hard_solves_quickly_and_valid():
    t0 = time.time()
    result = solve(parse_string(HARD))
    assert result is not None and is_solved(result)
    assert time.time() - t0 < 5.0


def test_unsolvable_grid_returns_none():
    # Constructed: every givens unit is duplicate-free (locally valid), but
    # cell (0,0)'s peers collectively contain all digits 1-9, so it has no
    # candidate and the puzzle can never complete.
    grid = [
        [0, 1, 2, 8, 0, 0, 0, 0, 0],
        [3, 5, 6, 0, 0, 0, 0, 0, 0],
        [4, 7, 0, 0, 0, 0, 0, 0, 0],
        [9, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
    ]
    assert is_valid(grid)
    peer_vals = {grid[r][c] for (r, c) in PEERS[(0, 0)]}
    assert set(range(1, 10)) <= peer_vals  # proof of unsolvability
    assert solve(grid) is None


def test_initially_invalid_grid_returns_none():
    grid = [[0] * 9 for _ in range(9)]
    grid[0][0] = 5
    grid[0][5] = 5  # duplicate in row 0
    assert not is_valid(grid)
    assert solve(grid) is None


def test_empty_grid_gets_valid_full_solution():
    result = solve([[0] * 9 for _ in range(9)])
    assert result is not None and is_solved(result)


def test_completed_valid_grid_returned_unchanged():
    result = solve([row[:] for row in EASY_SOLUTION])
    assert result == EASY_SOLUTION


def test_solver_does_not_mutate_input():
    grid = parse_string(EASY)
    before = [row[:] for row in grid]
    solve(grid)
    assert grid == before


def test_solution_respects_givens():
    grid = parse_string(HARD)
    result = solve(grid)
    assert result is not None
    for r in range(9):
        for c in range(9):
            if grid[r][c]:
                assert result[r][c] == grid[r][c]


def test_parse_string_and_format_roundtrip():
    grid = parse_string(EASY)
    assert len(grid) == 9 and all(len(row) == 9 for row in grid)
    assert grid[0][:3] == [5, 3, 0]
    with pytest.raises(ValueError):
        parse_string("123")
    text = format_grid(grid)
    assert "5 3 . | . 7 ." in text


def test_search_budget_raises_timeout():
    from app.solver import SolverTimeout
    sparse = parse_string(
        ".....5.8....6.1.43..........1.5........1.6...3......."
        "553.....61........4.........")
    with pytest.raises(SolverTimeout):
        solve(sparse, max_nodes=10_000)
