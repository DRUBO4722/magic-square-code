"""
Assignment 1: Magic Squares
Methods:
  1. CSP: constraint propagation + backtracking
  2. Simulated Annealing
  3. Genetic Algorithm

Run:
  python magic_squares.py --experiments
  python magic_squares.py --n 3 --method all
  python magic_squares.py --n 4 --method sa

Optional fixed cells:
  --givens "0:0=8,1:1=5"
Cell coordinates are zero-based (row:column=value).
"""

import argparse
import csv
import math
import random
import time
from typing import Dict, List, Optional, Tuple

Cell = Tuple[int, int]


def magic_constant(n: int) -> int:
    return n * (n * n + 1) // 2


def build_lines(n: int) -> List[List[Cell]]:
    """Rows, columns, main diagonal and secondary diagonal."""
    lines = []
    lines.extend([[(r, c) for c in range(n)] for r in range(n)])
    lines.extend([[(r, c) for r in range(n)] for c in range(n)])
    lines.append([(i, i) for i in range(n)])
    lines.append([(i, n - 1 - i) for i in range(n)])
    return lines


def parse_givens(text: str, n: int) -> Dict[Cell, int]:
    givens: Dict[Cell, int] = {}
    if not text.strip():
        return givens
    for item in text.split(","):
        left, value_text = item.split("=")
        r_text, c_text = left.split(":")
        cell, value = (int(r_text), int(c_text)), int(value_text)
        r, c = cell
        if not (0 <= r < n and 0 <= c < n):
            raise ValueError(f"Given cell {cell} is outside the {n}x{n} board.")
        if not (1 <= value <= n * n):
            raise ValueError(f"Given value {value} must be between 1 and {n*n}.")
        if cell in givens:
            raise ValueError(f"Cell {cell} was specified more than once.")
        if value in givens.values():
            raise ValueError(f"Given value {value} is repeated.")
        givens[cell] = value
    return givens


def objective(board: List[List[int]]) -> int:
    """Sum of absolute deviations of all required lines from the magic constant."""
    n = len(board)
    target = magic_constant(n)
    lines = build_lines(n)
    return sum(abs(sum(board[r][c] for r, c in line) - target)
               for line in lines)


def is_magic(board: List[List[int]]) -> bool:
    n = len(board)
    flat = [v for row in board for v in row]
    return (sorted(flat) == list(range(1, n * n + 1))
            and objective(board) == 0)


def check_givens(board: List[List[int]], givens: Dict[Cell, int]) -> bool:
    return all(board[r][c] == v for (r, c), v in givens.items())


def validate_n(n: int) -> None:
    if n == 2:
        raise ValueError("A normal 2x2 magic square does not exist.")
    if n < 1:
        raise ValueError("N must be positive.")


# ---------------------------------------------------------------------
# 1. CSP: constraint propagation + backtracking
# ---------------------------------------------------------------------

def solve_csp(n: int, givens: Dict[Cell, int],
              node_limit: int = 2_000_000) -> Tuple[Optional[List[List[int]]], int]:
    """
    Each cell is a variable; its domain is {1,...,N^2}.
    All-different and line-sum constraints are propagated.
    Backtracking assigns one variable at a time.
    node_limit makes experiments finite on difficult instances.
    """
    validate_n(n)
    target = magic_constant(n)
    lines = build_lines(n)
    all_cells = [(r, c) for r in range(n) for c in range(n)]
    board = [[0] * n for _ in range(n)]
    used = set()

    for (r, c), value in givens.items():
        if value in used:
            return None, 0
        board[r][c] = value
        used.add(value)

    # Reject an immediately impossible set of fixed values.
    for line in lines:
        s = sum(board[r][c] for r, c in line)
        count = sum(board[r][c] == 0 for r, c in line)
        if s > target or (count == 0 and s != target):
            return None, 0

    nodes = 0
    numbers = set(range(1, n * n + 1))

    def line_bounds_ok(remaining: set) -> bool:
        """Necessary lower/upper bounds for every partially filled line."""
        ordered = sorted(remaining)
        for line in lines:
            vals = [board[r][c] for r, c in line]
            current = sum(vals)
            empty = vals.count(0)
            if current > target:
                return False
            if empty == 0:
                if current != target:
                    return False
            else:
                if len(ordered) < empty:
                    return False
                minimum = sum(ordered[:empty])
                maximum = sum(ordered[-empty:])
                if current + minimum > target:
                    return False
                if current + maximum < target:
                    return False
        return True

    def candidates(cell: Cell, remaining: set) -> List[int]:
        r, c = cell
        result = []
        for value in sorted(remaining):
            board[r][c] = value
            rem = remaining - {value}
            if line_bounds_ok(rem):
                result.append(value)
            board[r][c] = 0
        return result

    def backtrack(remaining: set) -> bool:
        nonlocal nodes
        if nodes >= node_limit:
            return False
        nodes += 1

        unassigned = [(r, c) for r, c in all_cells if board[r][c] == 0]
        if not unassigned:
            return objective(board) == 0

        # Minimum Remaining Values (MRV): choose the cell with fewest
        # currently feasible values.
        best_cell = None
        best_values = None
        for cell in unassigned:
            vals = candidates(cell, remaining)
            if not vals:
                return False
            if best_values is None or len(vals) < len(best_values):
                best_cell, best_values = cell, vals
                if len(vals) == 1:
                    break

        r, c = best_cell
        for value in best_values:
            board[r][c] = value
            if backtrack(remaining - {value}):
                return True
            board[r][c] = 0
        return False

    if backtrack(numbers - used):
        return [row[:] for row in board], nodes
    return None, nodes


# ---------------------------------------------------------------------
# Shared representation for local-search methods
# ---------------------------------------------------------------------

def make_board(n: int, givens: Dict[Cell, int],
               chromosome: List[int]) -> List[List[int]]:
    board = [[0] * n for _ in range(n)]
    for (r, c), value in givens.items():
        board[r][c] = value
    free_cells = [(r, c) for r in range(n) for c in range(n)
                  if (r, c) not in givens]
    for cell, value in zip(free_cells, chromosome):
        board[cell[0]][cell[1]] = value
    return board


def initial_chromosome(n: int, givens: Dict[Cell, int]) -> List[int]:
    remaining = [v for v in range(1, n * n + 1)
                 if v not in set(givens.values())]
    random.shuffle(remaining)
    return remaining


def free_cell_count(n: int, givens: Dict[Cell, int]) -> int:
    return n * n - len(givens)


# ---------------------------------------------------------------------
# 2. Simulated Annealing
# ---------------------------------------------------------------------

def simulated_annealing(n: int, givens: Dict[Cell, int],
                        max_steps: int = 100_000,
                        initial_temperature: float = 10.0,
                        cooling: float = 0.9995
                        ) -> Tuple[Optional[List[List[int]]], int, int]:
    """
    State: a permutation of the numbers not fixed by givens.
    Neighbour: swap two free positions.
    Minimized energy: sum of absolute line-sum errors.
    Worse moves are accepted with probability exp(-delta/T).
    """
    validate_n(n)
    current = initial_chromosome(n, givens)
    current_board = make_board(n, givens, current)
    current_cost = objective(current_board)
    best, best_cost = current[:], current_cost

    if current_cost == 0:
        return current_board, 0, 0
    if len(current) < 2:
        return None, current_cost, 0

    temperature = initial_temperature
    for step in range(1, max_steps + 1):
        if temperature <= 1e-12:
            break
        i, j = random.sample(range(len(current)), 2)
        candidate = current[:]
        candidate[i], candidate[j] = candidate[j], candidate[i]
        candidate_board = make_board(n, givens, candidate)
        candidate_cost = objective(candidate_board)
        delta = candidate_cost - current_cost

        if delta < 0 or random.random() < math.exp(-delta / temperature):
            current, current_cost = candidate, candidate_cost

        if current_cost < best_cost:
            best, best_cost = current[:], current_cost
            if best_cost == 0:
                return make_board(n, givens, best), 0, step

        temperature *= cooling

    result = make_board(n, givens, best)
    return (result if best_cost == 0 else None), best_cost, step


# ---------------------------------------------------------------------
# 3. Genetic Algorithm
# ---------------------------------------------------------------------

def order_crossover(parent1: List[int], parent2: List[int]) -> List[int]:
    """Order crossover (OX), preserving the permutation property."""
    size = len(parent1)
    if size < 2:
        return parent1[:]
    a, b = sorted(random.sample(range(size), 2))
    child: List[Optional[int]] = [None] * size
    child[a:b + 1] = parent1[a:b + 1]
    used = set(parent1[a:b + 1])
    fill = [x for x in parent2[b + 1:] + parent2[:b + 1] if x not in used]
    positions = list(range(b + 1, size)) + list(range(0, a))
    for pos, value in zip(positions, fill):
        child[pos] = value
    return [int(x) for x in child]


def genetic_algorithm(n: int, givens: Dict[Cell, int],
                      population_size: int = 100,
                      generations: int = 2_000,
                      mutation_rate: float = 0.15,
                      elite_count: int = 2
                      ) -> Tuple[Optional[List[List[int]]], int, int]:
    """
    A chromosome is a permutation of the free values.
    Fitness = 1 / (1 + line-sum error).
    Uses tournament selection, order crossover, swap mutation and elitism.
    """
    validate_n(n)
    length = free_cell_count(n, givens)
    if length == 0:
        board = make_board(n, givens, [])
        return (board if is_magic(board) else None), objective(board), 0

    population = [initial_chromosome(n, givens)
                  for _ in range(population_size)]
    best_chromosome = None
    best_cost = float("inf")

    def cost(chromosome: List[int]) -> int:
        return objective(make_board(n, givens, chromosome))

    def tournament(pop, costs, k=3):
        choices = random.sample(range(len(pop)), min(k, len(pop)))
        winner = min(choices, key=lambda idx: costs[idx])
        return pop[winner]

    for generation in range(generations + 1):
        costs = [cost(ch) for ch in population]
        idx = min(range(len(population)), key=lambda i: costs[i])
        if costs[idx] < best_cost:
            best_cost = costs[idx]
            best_chromosome = population[idx][:]
        if best_cost == 0:
            board = make_board(n, givens, best_chromosome)
            return board, 0, generation
        if generation == generations:
            break

        ranked = sorted(zip(costs, population), key=lambda item: item[0])
        new_population = [ch[:] for _, ch in ranked[:elite_count]]

        while len(new_population) < population_size:
            p1 = tournament(population, costs)
            p2 = tournament(population, costs)
            child = order_crossover(p1, p2)
            if len(child) >= 2 and random.random() < mutation_rate:
                i, j = random.sample(range(len(child)), 2)
                child[i], child[j] = child[j], child[i]
            new_population.append(child)
        population = new_population

    board = make_board(n, givens, best_chromosome)
    return (board if best_cost == 0 else None), int(best_cost), generations


def print_board(board: Optional[List[List[int]]]) -> None:
    if board is None:
        print("No solution found within the configured search budget.")
        return
    width = len(str(len(board) ** 2))
    for row in board:
        print(" ".join(f"{v:>{width}}" for v in row))
    print("Magic constant:", magic_constant(len(board)))
    print("Objective value:", objective(board))
    print("Valid magic square:", is_magic(board))


def run_one(n: int, method: str, givens: Dict[Cell, int],
            seed: int, node_limit: int):
    random.seed(seed)
    start = time.perf_counter()

    if method == "csp":
        board, effort = solve_csp(n, givens, node_limit=node_limit)
        score = 0 if board is not None else None
        effort_name = "search_nodes"
    elif method == "sa":
        board, score, effort = simulated_annealing(n, givens)
        effort_name = "steps"
    elif method == "ga":
        board, score, effort = genetic_algorithm(n, givens)
        effort_name = "generations"
    else:
        raise ValueError("Unknown method.")

    elapsed = time.perf_counter() - start
    return {
        "N": n, "method": method, "seed": seed,
        "success": board is not None,
        "objective": 0 if board is not None else score,
        "time_seconds": round(elapsed, 6),
        "effort_type": effort_name, "effort": effort,
        "board": board
    }


def run_experiments(sizes: List[int], trials: int, node_limit: int,
                    output: str) -> None:
    rows = []
    methods = ["csp", "sa", "ga"]
    for n in sizes:
        validate_n(n)
        for method in methods:
            for trial in range(trials):
                result = run_one(n, method, {}, seed=1000 + trial, node_limit=node_limit)
                rows.append({k: v for k, v in result.items() if k != "board"})
                print(f"N={n}, {method}, trial={trial+1}/{trials}: "
                      f"success={result['success']}, "
                      f"objective={result['objective']}, "
                      f"time={result['time_seconds']}s")

    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nExperimental results saved to: {output}")


def main():
    parser = argparse.ArgumentParser(description="Magic Square assignment")
    parser.add_argument("--n", type=int, default=3)
    parser.add_argument("--method", choices=["csp", "sa", "ga", "all"], default="all")
    parser.add_argument("--givens", type=str, default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--node-limit", type=int, default=2_000_000)
    parser.add_argument("--experiments", action="store_true")
    parser.add_argument("--sizes", type=str, default="3,4,5,6")
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--output", type=str, default="magic_square_results.csv")
    args = parser.parse_args()

    if args.experiments:
        sizes = [int(x) for x in args.sizes.split(",")]
        run_experiments(sizes, args.trials, args.node_limit, args.output)
        return

    validate_n(args.n)
    givens = parse_givens(args.givens, args.n)
    methods = ["csp", "sa", "ga"] if args.method == "all" else [args.method]
    for method in methods:
        print(f"\n--- {method.upper()} (N={args.n}) ---")
        result = run_one(args.n, method, givens, args.seed, args.node_limit)
        print(f"Success: {result['success']}")
        print(f"Objective: {result['objective']}")
        print(f"Time: {result['time_seconds']} seconds")
        print(f"Effort: {result['effort_type']} = {result['effort']}")
        print_board(result["board"])


if __name__ == "__main__":
    main()
