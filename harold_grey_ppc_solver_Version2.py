"""
Aggregate Production Planning — Harold Grey Apricot Farm
=========================================================
Problem: Section 3.5, Problem 25 — Nahmias & Olsen
         "Production and Operations Analysis"

Farmer Harold Grey needs to plan his workforce over 5 years
to minimize total cost subject to:
  - No inventory shortages
  - Integer workforce
  - All workers hired/fired are non-negative

Total Cost = Wage cost + Hiring cost + Firing cost + Inventory holding cost

Run:
    pip install scipy numpy
    python harold_grey_ppc_solver.py
"""

import numpy as np
from scipy.optimize import linprog, milp, LinearConstraint, Bounds

# ────────��────────────────────────────────────
# Problem Parameters
# ─────────────────────────────────────────────
DEMAND = [300_000, 120_000, 200_000, 110_000, 135_000]   # packages/year (5 years)
INITIAL_WORKERS = 3
INITIAL_INVENTORY = 20_000    # packages

WAGE_PER_WORKER     = 25_000  # $/worker/year
PRODUCTIVITY        = 30_000  # packages/worker/year
HIRE_COST           = 500     # $/worker hired
FIRE_COST           = 1_000   # $/worker fired
HOLDING_COST        = 0.04    # $/package/year

YEARS = len(DEMAND)


# ─────────────────────────────────────────────
# Approach A: Brute-Force Enumeration (readable)
# ─────────────────────────────────────────────
def compute_cost(workers_plan: list[int]) -> dict | None:
    """
    Given a workforce plan (list of worker counts for each year),
    compute total cost. Returns None if any constraint is violated.
    """
    total_cost = 0.0
    inventory = INITIAL_INVENTORY
    prev_workers = INITIAL_WORKERS

    yearly_details = []

    for year_idx, workers in enumerate(workers_plan):
        demand = DEMAND[year_idx]

        hired = max(0, workers - prev_workers)
        fired = max(0, prev_workers - workers)

        production = workers * PRODUCTIVITY
        inventory = inventory + production - demand

        if inventory < 0:
            return None  # shortage — infeasible

        wage_cost    = workers * WAGE_PER_WORKER
        hire_cost    = hired   * HIRE_COST
        fire_cost    = fired   * FIRE_COST
        holding_cost = inventory * HOLDING_COST

        year_cost = wage_cost + hire_cost + fire_cost + holding_cost
        total_cost += year_cost

        yearly_details.append({
            "year": year_idx + 1,
            "demand": demand,
            "workers": workers,
            "hired": hired,
            "fired": fired,
            "production": production,
            "inventory": inventory,
            "wage_cost": wage_cost,
            "hire_cost": hire_cost,
            "fire_cost": fire_cost,
            "holding_cost": holding_cost,
            "year_cost": year_cost,
        })

        prev_workers = workers

    return {"total_cost": total_cost, "details": yearly_details}


def brute_force_solve(max_workers: int = 15) -> dict:
    """
    Enumerate all possible constant or variable workforce plans.
    For 5 years and up to max_workers, this is max_workers^5 combinations.
    We cap at 12 workers to keep it fast.
    """
    best = None
    best_plan = None

    # Minimum workers needed in any year (ceil(demand / productivity))
    import math
    min_workers_per_year = [
        math.ceil(d / PRODUCTIVITY) for d in DEMAND
    ]
    global_min = max(min_workers_per_year)  # must cover peak demand

    print(f"Minimum workers to meet peak demand (Year 1): {global_min}")
    print(f"Searching workforce plans...")

    # For efficiency: try constant workforce plans first (Part A of the problem)
    print("\n--- Part A: Minimum Constant Workforce ---")
    for w in range(global_min, max_workers + 1):
        result = compute_cost([w] * YEARS)
        if result is not None:
            print(f"  Constant workforce = {w} workers → Total Cost = ${result['total_cost']:,.0f}")
            print_details(result["details"])
            return {"plan": [w] * YEARS, **result}

    return {}


def print_details(details: list[dict]) -> None:
    header = f"{'Year':>4} {'Demand':>10} {'Workers':>8} {'Hired':>6} {'Fired':>6} {'Inventory':>11} {'Year Cost':>12}"
    print(f"\n{header}")
    print("-" * len(header))
    for d in details:
        print(
            f"{d['year']:>4} {d['demand']:>10,} {d['workers']:>8} "
            f"{d['hired']:>6} {d['fired']:>6} {d['inventory']:>11,} "
            f"${d['year_cost']:>11,.0f}"
        )
    total = sum(d["year_cost"] for d in details)
    print(f"\n  {'Total Cost':>50} ${total:>11,.0f}")


# ─────────────────────────────────────────────
# Approach B: Excel Solver equivalent using scipy.optimize.milp
# (Mixed-Integer Linear Programming)
# ─────────────────────────────────────────────
def scipy_milp_solve() -> None:
    """
    Formulate the problem as a MILP and solve with scipy.
    
    Decision variables (integers):
        x[t] = workers in year t    (t = 1..5)
        h[t] = workers hired in year t
        f[t] = workers fired in year t
        s[t] = inventory at end of year t
    
    Total: 4 * 5 = 20 variables
    Order: [x1..x5, h1..h5, f1..f5, s1..s5]
    """
    T = YEARS
    n_vars = 4 * T  # x, h, f, s for each year

    # Indices
    ix = list(range(0, T))          # workers
    ih = list(range(T, 2 * T))      # hired
    if_ = list(range(2 * T, 3 * T)) # fired
    is_ = list(range(3 * T, 4 * T)) # inventory (surplus)

    # ── Objective: minimize total cost ──────────────────────────────────
    c = np.zeros(n_vars)
    for t in range(T):
        c[ix[t]]  = WAGE_PER_WORKER   # wage
        c[ih[t]]  = HIRE_COST          # hiring
        c[if_[t]] = FIRE_COST          # firing
        c[is_[t]] = HOLDING_COST       # holding

    # ── Constraints ─────────────────────────────────────────────────────
    # 1. Workforce balance: x[t] = x[t-1] + h[t] - f[t]
    #    → x[t] - h[t] + f[t] = x[t-1]
    # 2. Inventory balance: s[t] = s[t-1] + 30000*x[t] - demand[t]
    #    → s[t] - 30000*x[t] = s[t-1] - demand[t]
    #    (s[0] = INITIAL_INVENTORY, x[0] = INITIAL_WORKERS)

    A_eq_rows = []
    b_eq = []

    for t in range(T):
        # Workforce balance
        row = np.zeros(n_vars)
        row[ix[t]] = 1
        row[ih[t]] = -1
        row[if_[t]] = 1
        if t == 0:
            b_eq.append(INITIAL_WORKERS)
        else:
            row[ix[t - 1]] = -1
            b_eq.append(0)
        A_eq_rows.append(row)

        # Inventory balance
        row2 = np.zeros(n_vars)
        row2[is_[t]] = 1
        row2[ix[t]] = -PRODUCTIVITY
        if t == 0:
            b_eq.append(INITIAL_INVENTORY - DEMAND[t])
        else:
            row2[is_[t - 1]] = -1
            b_eq.append(-DEMAND[t])
        A_eq_rows.append(row2)

    A_eq = np.array(A_eq_rows)
    b_eq = np.array(b_eq, dtype=float)

    constraints = LinearConstraint(A_eq, lb=b_eq, ub=b_eq)

    # All variables >= 0
    lb = np.zeros(n_vars)
    ub = np.full(n_vars, np.inf)
    bounds = Bounds(lb=lb, ub=ub)

    # All variables are integers
    integrality = np.ones(n_vars)

    result = milp(c, constraints=constraints, integrality=integrality, bounds=bounds)

    if result.success:
        x = result.x
        workers = [int(round(x[ix[t]])) for t in range(T)]
        hired   = [int(round(x[ih[t]])) for t in range(T)]
        fired   = [int(round(x[if_[t]])) for t in range(T)]
        inv     = [int(round(x[is_[t]])) for t in range(T)]

        print("\n--- Part B: MILP Optimal (Variable Workforce) ---")
        header = f"{'Year':>4} {'Demand':>10} {'Workers':>8} {'Hired':>6} {'Fired':>6} {'Inventory':>11}"
        print(header)
        print("-" * len(header))
        for t in range(T):
            print(
                f"{t+1:>4} {DEMAND[t]:>10,} {workers[t]:>8} "
                f"{hired[t]:>6} {fired[t]:>6} {inv[t]:>11,}"
            )

        # Recompute cost breakdown
        result_check = compute_cost(workers)
        if result_check:
            print_details(result_check["details"])
            print(f"\n  Optimal Total Cost (MILP): ${result.fun:,.0f}")
    else:
        print(f"MILP solver failed: {result.message}")


if __name__ == "__main__":
    print("=" * 70)
    print("HAROLD GREY APRICOT FARM - WORKFORCE PLANNING OPTIMIZATION")
    print("=" * 70)
    
    # Run Part A: Constant Workforce
    brute_force_solve(max_workers=15)
    
    # Run Part B: Variable Workforce (MILP)
    scipy_milp_solve()
    
    print("\n" + "=" * 70)
    print("OPTIMIZATION COMPLETE")
    print("=" * 70)