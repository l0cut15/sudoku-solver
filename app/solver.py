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


MAX_NODES = 200_000  # search budget; ~1-2 s on rpi5. Real puzzles need < 1k.


class SolverTimeout(RuntimeError):
    """The search budget ran out before a solution (or proof of none) was found."""


def solve(grid: list[list[int]], max_nodes: int = MAX_NODES) -> list[list[int]] | None:
    """Solve a Sudoku grid with backtracking + MRV over bitmask candidates.

    Returns a new 9x9 grid, or None if the puzzle has no solution.
    Given digits are never modified; an already-invalid grid yields None.
    Raises SolverTimeout if more than `max_nodes` placements are tried
    (adversarial near-empty / unsolvable grids could otherwise run for minutes).
    """
    work = [row[:] for row in grid]
    if not is_valid(work):
        return None

    # Bit d-1 set in rows[r] / cols[c] / boxes[b] means digit d is used there.
    rows, cols, boxes = [0] * 9, [0] * 9, [0] * 9
    empties: list[tuple[int, int, int]] = []
    for r in range(9):
        for c in range(9):
            b = (r // 3) * 3 + c // 3
            v = work[r][c]
            if v:
                bit = 1 << (v - 1)
                rows[r] |= bit
                cols[c] |= bit
                boxes[b] |= bit
            else:
                empties.append((r, c, b))
    nodes = 0

    def backtrack() -> bool:
        nonlocal nodes
        if not empties:
            return True
        # MRV: pick the empty cell with the fewest candidates.
        best_i, best_free, best_n = -1, 0, 10
        for i, (r, c, b) in enumerate(empties):
            free = ~(rows[r] | cols[c] | boxes[b]) & 0x1FF
            n = free.bit_count()
            if n < best_n:
                best_i, best_free, best_n = i, free, n
                if n <= 1:
                    break
        if best_n == 0:
            return False  # dead end
        r, c, b = empties[best_i]
        empties[best_i] = empties[-1]
        empties.pop()
        free = best_free
        while free:
            bit = free & -free
            free ^= bit
            nodes += 1
            if nodes > max_nodes:
                raise SolverTimeout(f"no result after {max_nodes} placements")
            rows[r] |= bit
            cols[c] |= bit
            boxes[b] |= bit
            work[r][c] = bit.bit_length()
            if backtrack():
                return True
            rows[r] ^= bit
            cols[c] ^= bit
            boxes[b] ^= bit
        work[r][c] = 0
        empties.append((r, c, b))
        empties[best_i], empties[-1] = empties[-1], empties[best_i]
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
