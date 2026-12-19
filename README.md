# NSGA-II Multi-Objective Portfolio Optimizer (Pareto Frontier)

An evolutionary quantitative finance engine built with **Python**, **NumPy**, **Pandas**, **Matplotlib**, and **Streamlit** that implements the **Non-dominated Sorting Genetic Algorithm II (NSGA-II)** from scratch to map the **3-objective Pareto frontier**: maximizing **Expected Return**, minimizing **95% CVaR tail risk**, and minimizing **HHI portfolio concentration**.

🚀 **Live Demo:** [Try the NSGA-II Portfolio Optimizer Here](https://oscar-nsga2-portfolio.streamlit.app/)

## Modular NSGA-II Evolutionary Optimization Architecture
```mermaid
flowchart LR
    A["Multi-Asset Returns (N = 8)<br/>Heavy-Tailed Student-t Simulation"] --> B["Dirichlet Initial Population<br/>Simplex Projection & Max Weight Cap"]
    B --> C["3-Objective Evaluation<br/>Return • 95% CVaR • HHI Index"]
    C --> D["NSGA-II Selection Loop<br/>Fast Non-Dominated Sort & Crowding"]
    D --> E["Pareto Frontier (Rank 0)<br/>Optimal Allocation & Sharpe Audit"]
```

## Project Structure
* `src/market_assets_data.py` — Generates correlated daily return series across 8 asset classes (equities, treasuries, gold, commodities, digital assets, REITs, corporate bonds) with heavy-tailed Student-t shocks and realistic covariance structure.
* `src/nsga2_optimizer.py` — Implements a from-scratch **NSGA-II** evolutionary optimizer featuring fast non-dominated sorting, crowding distance preservation, arithmetic crossover, Gaussian mutation, iterative simplex weight projection, and 1/N equal-weight benchmarking.
* `app.py` — Interactive Streamlit workstation with controls for population size, generations, mutation rate, and per-asset weight caps, rendering the 3-objective Pareto frontier, selectable portfolio allocations, and asset universe metrics.
* `requirements.txt` — Project dependencies.

## Key Technical Highlights
* **From-Scratch Evolutionary Engine:** Executes multi-objective selection without external optimization black boxes, maintaining spread across the Pareto front via crowding distance.
* **Tail-Risk & Diversification Awareness:** Replaces simple Gaussian variance with **95% Conditional Value at Risk (CVaR)** and penalizes over-concentration via the **Herfindahl-Hirschman Index (HHI)**.
* **Constraint-Preserving Projection:** Guarantees every candidate and offspring remains strictly long-only ($\sum w_i = 1, 0 \le w_i \le w_{\max}$) after crossover and mutation.

<img width="932" height="393" alt="image" src="https://github.com/user-attachments/assets/93ddb3c0-1d2f-4b68-8d0c-9a671b3652a7" />
