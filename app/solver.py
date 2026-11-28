"""Backtracking Sudoku solver — pure Python stdlib, no third-party imports.

Grids are 9x9 lists of ints where 0 means empty.
"""
from __future__ import annotations

DIGITS = frozenset(range(1, 10))


def _unit_lists() -> list[list[tuple[int, int]]]:
    """All 27 units: 9 rows, 9 cols, 9 boxes."""
    units: list[list[tuple[int, int]]] = []
    for r in range(9):
        units.append([(r, c) for c in range(9)])
    for c in range(9):
        units.append([(r, c) for r in range(9)])
    for br in range(0, 9, 3):
        for bc in range(0, 9, 3):
            units.append([(br + dr, bc + dc) for dr in range(3) for dc in range(3)])
    return units


UNITS = _unit_lists()

# peers[cell] = set of cells that share a unit with `cell`
PEERS: dict[tuple[int, int], set[tuple[int, int]]] = {}
for _u in UNITS:
    for _c in _u:
        PEERS.setdefault(_c, set()).update(x for x in _u if x != _c)


def parse_string(text: str) -> list[list[int]]:
    """Parse 81 digits/`.`-characters (whitespace ignored) into a grid."""
    chars = [ch for ch in text if ch not in " \t\r\n|+-"]
    if len(chars) != 81:
        raise ValueError(f"expected 81 cell chars, got {len(chars)}")
    grid = []
    for r in range(9):
        row = []
        for c in range(9):
            ch = chars[r * 9 + c]
            row.append(0 if ch in ".0" else int(ch))
        grid.append(row)
    return grid


def is_valid(grid: list[list[int]]) -> bool:
    """True if no unit contains a duplicate non-zero digit."""
    for unit in UNITS:
        seen = set()
        for cell in unit:
            v = grid[cell[0]][cell[1]]
            if v == 0:
                continue
            if v in seen:
                return False
            seen.add(v)
    return True


def is_solved(grid: list[list[int]]) -> bool:
    """True if grid is complete (no blanks) and valid."""
    return all(grid[r][c] != 0 for r in range(9) for c in range(9)) and is_valid(grid)


def _candidates(grid: list[list[int]], r: int, c: int) -> set[int]:
    used = {grid[pr][pc] for (pr, pc) in PEERS[(r, c)]}
    return set(DIGITS) - used


def solve(grid: list[list[int]]) -> list[list[int]] | None:
    """Solve a Sudoku grid with backtracking + MRV + constraint propagation.

    Returns a new 9x9 grid, or None if the puzzle has no solution.
    Given digits are never modified; an already-invalid grid yields None.
    """
    work = [row[:] for row in grid]
    if not is_valid(work):
        return None

    def find_empty() -> tuple[int, int] | None:
        """MRV: pick the empty cell with the fewest candidates."""
        best: tuple[int, int] | None = None
        best_cands: set[int] | None = None
        for r in range(9):
            for c in range(9):
                if work[r][c] == 0:
                    cands = _candidates(work, r, c)
                    if best_cands is None or len(cands) < len(best_cands):
                        best, best_cands = (r, c), cands
                        if not cands:  # dead end pruned immediately
                            return best
        return best

    def backtrack() -> bool:
        cell = find_empty()
        if cell is None:
            return True  # no empty cells left
        r, c = cell
        for d in sorted(_candidates(work, r, c)):
            work[r][c] = d
            if backtrack():
                return True
            work[r][c] = 0
        return False

    return work if backtrack() else None


def format_grid(grid: list[list[int]]) -> str:
    """Human-readable 9x9 rendering with box separators."""
    lines = []
    for r in range(9):
        if r in (3, 6):
            lines.append("------+-------+------")
        row = " ".join(str(grid[r][c]) if grid[r][c] else "." for c in range(3))
        row += " | " + " ".join(str(grid[r][c]) if grid[r][c] else "." for c in range(3, 6))
        row += " | " + " ".join(str(grid[r][c]) if grid[r][c] else "." for c in range(6, 9))
        lines.append(row)
    return "\n".join(lines)
