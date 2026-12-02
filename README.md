# KIRO 2026 — Robust Maritime Container Routing (5th Place)

Archive of our 5th-place solution for KIRO 2026 (Renault Group — Robust Maritime Container Routing).

---

## Problem Overview

The challenge models a **two-stage robust maritime container routing problem** under a **Min-Max** worst-case objective across disruption scenarios:

$$\min_{x, y} \; \max_{s \in \mathcal{S}} C(x^s, y^s)$$

All three competition instances share the same underlying logistics network (**55 ports** including `SPOT`, **48 inland sites** with **14 container-reuse hubs** totaling `21,004` TEU capacity, **11 carriers** including `SPOT`, **213 flows** totaling `76,783` TEU, and **4,407 candidate routes**), while differing in their failure structure:

- **Routing & deterministic recourse**: Each flow selects nominal integer allocations $x_r \ge 0$ on at most **2 active routes** ($\sum_r u_r \le 2$). Under any disruption scenario $s \in \mathcal{S}$, failed routes drop to zero and their flow deterministically shifts to the surviving route of the pair (single active routes must survive every scenario).
- **Empty container reuse ($y$)**: Outbound and inbound routes belonging to the same carrier at a reuse-enabled inland site can be paired into $y_{r_1, r_2}$ to avoid empty truck repositioning, surviving in scenario $s$ only if both $r_1$ and $r_2$ survive.
- **Coupling & semi-continuous constraints**: Every scenario must satisfy port handling limits (`manut(p)`), carrier volume ceilings (`trans(m)`), minimum volume commitments ($\lceil \alpha \cdot \text{trans}(m) \rceil$ whenever a regular carrier is used in $s$), and carrier site limits (`sites(m)`), with fixed per-site carrier contract costs.

| Instance | Scenarios $\|\mathcal{S}\|$ | Min Threshold $\alpha$ | Disruption Profile | Pure `SPOT` Cost | Proven Dual Lower Bound |
|---|---:|---:|---|---:|---:|
| `alliances` | 17 | 0.15 | Whole-carrier / alliance outages | 515.36M USD | $\ge$ 266.00M USD |
| `reliability` | 31 | 0.05 | Failures correlated with low-cost offers | 515.36M USD | $\ge$ 269.11M USD |
| `strikes` | 38 | 0.15 | Targeted port & regional strikes | 515.36M USD | $\ge$ 255.09M USD |

---

## Solution Architecture

The repository decouples a strict validation and persistence core from pluggable optimization solvers (`< 3,000` lines rule enforced via AST tree-shaking in `scripts/export_code.py`):

1. **Exact Verifier & Atomic Persistence (`src/problem/adapter.py`, `src/core/manager.py`)**:
   - Precomputes contiguous NumPy arrays (`int64`/`float64`/`bool_`), enforces strict JSON schema validation, double-counts port departures/arrivals (critical for self-looping `SPOT`), applies a `1e-6` numerical safety margin (10× stricter than the `1e-5` platform tolerance), and performs atomic disk round-trips before accepting any record.
2. **Constructive Robust Baseline (`src/solvers/baseline.py`)**:
   - Greedy multi-scenario savings heuristic ($O(S)$ evaluation per candidate route/pair), iterative repair of $\alpha \cdot \text{trans}(m)$ violations, and $O(R \log R)$ two-pointer empty container reuse matching.
3. **Sparse Differential MILP under Gurobi (`src/solvers/exact_mip.py`, `src/solvers/diff_matheuristic.py`)**:
   - Linearizes deterministic rerouting exactly via continuous increments $\delta_r^s = x_r^s - x_r \ge 0$ without quadratic variables, compresses carrier-site activations $e_{m,t}^s$ with exact conflict cliques, and pairs relaxed/critical-scenario reuse with exact integer reuse optimization (`solve_exact_reuse_gurobi`).
4. **Matheuristics: Fix-and-Optimize & Joint Exact LNS (`finisher.py`, `diff_matheuristic.py`, `contract_lns.py`, `exact_xy_lns.py`, `sprint_polisher.py`, `final_solver.py`)**:
   - **Stage A / B Matheuristics** (`finisher.py`, `diff_matheuristic.py`): global 213-flow contract re-optimization (`FIXED_E0`, `FREE_E0_m`) and Fix-and-Optimize windows targeting `SPOT`, bottleneck ports, and worst-case scenarios.
   - **Joint Exact $(u, x, y, e_0)$ LNS** (`exact_xy_lns.py`, `sprint_polisher.py`, `final_solver.py`): keeps all 213 flow splits $x$ free outside the window while embedding the exact reuse matrix $y_{r_1, r_2}$ across every scenario—eliminating relaxation bias (< 0.0001% MIP-to-checker gap) and unlocking untruncated 18–28 flow surgical optimization around reuse hubs.
5. **High-Speed Numba ALNS / VND & GPU Exploration (`src/solvers/meta_solver.py`, `src/solvers/gpu_basin_search.py`)**:
   - `@njit(cache=True)` incremental $O(S)$ state evaluator reaching **1.68M evals/s** (`alliances`), **1.40M evals/s** (`reliability`), and **486k evals/s** (`strikes`), coupled with multi-start VND and 8-operator ALNS + simulated annealing.
   - Optional CUDA Parallel Tempering (`gpu_basin_search.py` via CuPy) using `uint64` site/failure bitmasks.
6. **Rigorous Dual Lower Bounds (`src/solvers/exact_mip.py`, `src/solvers/exact_cpsat.py`)**:
   - Sparse Differential LP + Gurobi root cuts and CP-SAT Phase 1 bounds establish a proven total lower bound of **$\ge$ 790.20M USD** (`alliances >= 266.00M`, `reliability >= 269.11M`, `strikes >= 255.09M`).

---

## Results Summary

| Version | Approach | `alliances` | `reliability` | `strikes` | **Total (USD)** | Gain vs `v0` | Gap vs LB (`790.2M$`) | Standalone Code |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`v0`** | `baseline` | 333.07M | 311.57M | 348.75M | **993.4M$** | — | 25.7% | 1,296 lines |
| **`v1`** | `exact_mip + finisher` & Numba ALNS/VND | 275.58M | 284.50M | 273.09M | **833.2M$** | -16.1% | 5.4% | 2,670 lines |
| **`v4`** | `baseline + diff_matheuristic` | 271.69M | 279.86M | 260.99M | **812.6M$** | -18.2% | 2.83% | 2,184 lines |
| **`v5`** | `cold_basin + diff_matheuristic` | 271.69M | 279.78M | 260.99M | **812.5M$** | -18.2% | **< 2.8%** | 2,184 lines |
| **Final** | `exact_xy_lns + sprint_polisher` (`final_solver`) | **271.66M** | **279.36M** | **260.99M** | **812.0M$** | **-18.3%** | **2.69%** | **1,970 lines (< 3,000)** |

*Note: Exact best validated solutions archived in `best_solutions/` total `812,011,493 USD` (`271,659,914` / `279,362,207` / `260,989,372`).*

---

## Repository Structure

```text
.
├── .gitignore
├── README.md
├── requirements.txt
├── best_solutions/               # Best validated solutions (.json + .meta.json)
├── data/                         # Competition instances go here (excluded via .gitignore)
│   └── .gitkeep
├── docs/
│   └── journal_demarche.md       # Full chronological technical log (in French)
├── scripts/
│   ├── autopilot.py              # Continuous UCB solver portfolio runner
│   ├── benchmark.py              # Multi-solver / multi-seed A/B benchmark
│   ├── check_env.py              # Environment check (NumPy, Numba, Gurobi, OR-Tools)
│   ├── dashboard.py              # Global validation, score share & cost breakdown
│   ├── export_code.py            # AST tree-shaking bundler (< 3,000 lines check)
│   ├── export_submission.py      # Solution validation & submission zip builder
│   ├── inspect_data.py           # Dataset statistics & schema summary
│   ├── merge_solutions.py        # Safe monotone team solution merger
│   ├── profile_solver.py         # cProfile CPU bottleneck profiler
│   └── run_batch.py              # Parallel solver runner
├── src/
│   ├── core/                     # ProblemAdapter interface & atomic SolutionManager
│   ├── meta/                     # ALNS, SA, VND, ColumnPool, Set Partitioning, MIP/CP-SAT utils
│   ├── problem/                  # KIRO 2026 ProblemAdapter, verifier & cost_breakdown
│   └── solvers/                  # Baseline, MILP, CP-SAT, Numba ALNS/VND & Joint Exact-XY solvers
└── tests/
    ├── test_framework.py         # Unit tests for core & meta-heuristic components
    └── test_problem.py           # Exact verifier, round-trip & hard-constraint unit tests
```

---

## Installation & Execution

### 1. Setup

```bash
git clone https://github.com/corentinguirauden-04/kiro-2026-maritime-routing.git
cd kiro-2026-maritime-routing
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

> **Note:** Gurobi solvers (`exact_mip`, `diff_matheuristic`, `exact_xy_lns`, `final_solver`, etc.) require a valid Gurobi license for models exceeding 2,000 variables. The constructive `baseline`, `scipy` HiGHS (`set_partitioning`), `ortools` CP-SAT (`exact_cpsat`), and `numba` ALNS/VND (`meta_solver`) components run without a commercial license.

### 2. Run Unit Tests

```bash
pytest -v
# or using standard library unittest:
python -m unittest discover -s tests -v
```

### 3. Run Solvers & Evaluate Solutions

Place the official competition `.json` files inside `data/` (`data/alliances.json`, `data/reliability.json`, `data/strikes.json`), then run:

```bash
# Check environment and inspect instances
python scripts/check_env.py
python scripts/inspect_data.py

# Run constructive baseline or full standalone solver
python scripts/run_batch.py --solver baseline --workers 1
python scripts/run_batch.py --solver final_solver --time-limit 300 --workers 3

# Validate best_solutions/ and print cost breakdown
python scripts/dashboard.py --breakdown

# Bundle reproducible code (< 3,000 lines check via AST tree-shaking)
python scripts/export_code.py --solvers baseline final_solver --zip code_submission.zip
```

---

## Detailed Technical Log (French)

For readers interested in the full chronological engineering log—including MILP reformulation details, barrier Cholesky sparsity bottlenecks, `cProfile` optimizations, failed approaches, and dual bound derivations—see [docs/journal_demarche.md](docs/journal_demarche.md).
