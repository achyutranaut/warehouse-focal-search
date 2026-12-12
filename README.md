# Latency-Aware Focal Search with Lightweight Regression-Based Heuristics

Research and engineering codebase for **Dynamic Warehouse Robot Navigation** using **3-heap Focal Search** guided by lightweight regression-based learned heuristics, preserving strict $w$-suboptimality bounds ($C \le w \cdot C^*$) while minimizing end-to-end wall-clock planning time.

## Environment Setup

```bash
./.venv/bin/python -m pip install -e ".[dev]"
```

## Running Tests

Always run Python and pytest through the repository virtual environment:

```bash
./.venv/bin/python -m pytest -v
```

## Repository Structure

```text
.
├── AGENTS.md                     # Mandatory environment and testing rules
├── pyproject.toml                # Package specification and dependencies
├── README.md
├── configs/
│   ├── maps.yaml                 # MovingAI paths + exact dimension/free-cell assertions + synthetic splits
│   ├── scenarios.yaml            # S0–S4 dynamic event parameters & cell-change sweep k in {1%, 5%, 10%}
│   └── experiments.yaml          # >=30 seeds, w in {1.1, 1.2, 1.5, 2.0}, model grids, ablations
├── data/
│   ├── raw/movingai/             # Official MovingAI .map files
│   ├── synthetic/                # Seed-split synthetic warehouse layouts (Set A train, B val, C test)
│   └── processed/                # Backward-Dijkstra labeled datasets (.npz)
├── src/
│   ├── env/                      # Immutable MapVersion, integral images, MovingAI loader, synthetic & dynamic events
│   ├── search/                   # SearchResult/Planner contracts, A*/WA*/GBFS/UCS, 3-heap Focal Search
│   ├── ml/                       # O(1) 10-feature extractor, dataset builder, model training, pure-Python/NumPy inference
│   ├── eval/                     # Microbenchmarks, 2-run replay profiler, bound auditor, stats, Pareto plots
│   └── viz/                      # Interactive Pygame side-by-side replanning demo
├── scripts/                      # Numbered pipeline scripts (00–05)
└── tests/                        # Phase-gated pytest suite
```

## Implementation Phases

- **Phase 0 (Setup & Contracts):** Package setup, YAML configs, immutable `MapVersion` and `SearchResult`/`Planner` contracts, smoke tests.
- **Phase 1 (Core Search, O(1) Features, Inference Parity):** MovingAI parser/assertions, `O(W*H)` integral images & `O(1)` 10-feature extraction, A*/WA*/GBFS/Backward Dijkstra, 3-heap Focal Search with reopening, pure-Python vs NumPy inference parity.
- **Phase 2 (Dynamic Scenarios & ML Pipeline):** Synthetic split generator (Sets A/B/C), dynamic events `S0`–`S4`, Backward-Dijkstra dataset builder without map leakage, model training & B4b tuning.
- **Phase 3 (Evaluation, Statistics, Visualization):** Per-call microbenchmarks, 2-run replay profiler, bound auditor, Wilcoxon/Holm stats, Pareto & crossover plots, Pygame interactive demo.
# warehouse-focal-search
