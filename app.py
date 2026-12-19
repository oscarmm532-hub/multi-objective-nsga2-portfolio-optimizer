import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from market_assets_data import generate_multi_asset_returns
from nsga2_optimizer import run_nsga2_portfolio_optimization

st.set_page_config(
    page_title="NSGA-II Multi-Objective Portfolio Optimizer",
    page_icon="📈",
    layout="wide",
)

st.title("📈 NSGA-II Multi-Objective Portfolio Optimizer (Pareto Frontier)")
st.markdown(
    "Evolutionary quantitative portfolio optimizer built with **Python**, **NumPy**, **Pandas**,"
    " **Matplotlib**, and **Streamlit** using a from-scratch **NSGA-II** algorithm to map the"
    " **3-objective Pareto frontier**: maximize **Expected Return**, minimize **95% CVaR tail"
    " risk**, and minimize **HHI concentration**."
)

with st.sidebar:
  st.header("NSGA-II Evolutionary Controls")
  pop_size = st.slider("Population Size", 40, 140, 80, 20)
  n_gen = st.slider("Generations", 15, 60, 35, 5)
  mut_rate = st.slider("Mutation Rate", 0.05, 0.50, 0.25, 0.05)
  max_w = st.slider("Max Weight per Asset (%)", 20, 60, 40, 5) / 100.0
  seed = st.number_input("Market Simulation Seed", min_value=1, max_value=999, value=42)

df_rets, asset_summary = generate_multi_asset_returns(n_days=756, seed=int(seed))
res = run_nsga2_portfolio_optimization(
    df_rets,
    pop_size=pop_size,
    n_generations=n_gen,
    mutation_rate=mut_rate,
    max_weight=max_w,
    seed=int(seed),
)
pf_df = res["pareto_df"]
eq_stats = res["equal_weight"]
best_sharpe = pf_df.iloc[0]

m1, m2, m3, m4 = st.columns(4)
m1.metric("Pareto-Optimal Portfolios", f"{res['n_pareto_solutions']}")
m2.metric(
    "Best Sharpe Portfolio",
    f"{best_sharpe['sharpe_ratio']:.2f}",
    delta=f"{best_sharpe['sharpe_ratio'] - eq_stats['sharpe_ratio']:+.2f} vs 1/N",
)
m3.metric(
    "Top Portfolio Return / CVaR",
    f"{best_sharpe['annual_return_pct']:.1f}% / {best_sharpe['annual_cvar_95_pct']:.1f}%",
)
m4.metric(
    "Effective Assets (1/HHI)",
    f"{best_sharpe['effective_n_assets']:.2f} / 8",
    delta=f"HHI: {best_sharpe['hhi_concentration']:.3f}",
)

col_pf, col_div = st.columns([1.2, 1.0])

with col_pf:
  st.subheader("1. Pareto Frontier: Return vs. 95% CVaR Tail Risk")
  fig1, ax1 = plt.subplots(figsize=(6.8, 4.4), dpi=150)
  sc = ax1.scatter(
      pf_df["annual_cvar_95_pct"],
      pf_df["annual_return_pct"],
      c=pf_df["effective_n_assets"],
      cmap="viridis",
      s=68,
      edgecolor="#111827",
      linewidth=0.6,
      alpha=0.92,
      label="NSGA-II Pareto Front",
  )
  ax1.scatter(
      [eq_stats["annual_cvar_95_pct"]],
      [eq_stats["annual_return_pct"]],
      color="#dc2626",
      marker="*",
      s=220,
      edgecolor="#111827",
      label="Equal-Weight (1/N) Baseline",
  )
  ax1.scatter(
      [best_sharpe["annual_cvar_95_pct"]],
      [best_sharpe["annual_return_pct"]],
      color="#f59e0b",
      marker="D",
      s=95,
      edgecolor="#111827",
      label="Max Sharpe Portfolio",
  )
  cbar = plt.colorbar(sc, ax=ax1)
  cbar.set_label("Effective N Assets (1 / HHI)")
  ax1.set_xlabel("Annualized 95% CVaR Tail Risk (%)")
  ax1.set_ylabel("Annualized Expected Return (%)")
  ax1.set_title("Return vs. Tail Risk Colored by Diversification", fontsize=10.5, fontweight="bold")
  ax1.grid(True, linestyle="--", alpha=0.35)
  ax1.legend(fontsize=8.2, loc="lower right")
  plt.tight_layout()
  st.pyplot(fig1)

with col_div:
  st.subheader("2. Selected Portfolio Asset Allocation")
  selected_id = st.selectbox(
      "Inspect Pareto Portfolio",
      options=pf_df["portfolio_id"].tolist(),
      index=0,
  )
  row_sel = pf_df[pf_df["portfolio_id"] == selected_id].iloc[0]
  asset_names = res["asset_names"]
  weights_sel = [float(row_sel[name]) for name in asset_names]

  fig2, ax2 = plt.subplots(figsize=(6.0, 3.85), dpi=150)
  y_pos = np.arange(len(asset_names))
  bars = ax2.barh(y_pos, weights_sel, color="#2563eb", edgecolor="#111827", linewidth=0.6)
  ax2.set_yticks(y_pos)
  ax2.set_yticklabels(asset_names, fontsize=8.8)
  ax2.invert_yaxis()
  ax2.set_xlabel("Allocation Weight (%)")
  ax2.set_title(
      f"{selected_id} | Ret: {row_sel['annual_return_pct']:.1f}% | CVaR: {row_sel['annual_cvar_95_pct']:.1f}% | Sharpe: {row_sel['sharpe_ratio']:.2f}",
      fontsize=9.5,
      fontweight="bold",
  )
  ax2.grid(axis="x", linestyle="--", alpha=0.35)
  for bar, val in zip(bars, weights_sel):
    if val >= 0.5:
      ax2.text(val + 0.6, bar.get_y() + bar.get_height() / 2.0, f"{val:.1f}%", va="center", fontsize=8.0)
  plt.tight_layout()
  st.pyplot(fig2)

st.divider()

col_tbl, col_assets = st.columns([1.3, 0.9])

with col_tbl:
  st.subheader("3. Top Pareto-Optimal Portfolios (Sorted by Sharpe)")
  show_cols = [
      "portfolio_id",
      "annual_return_pct",
      "annual_vol_pct",
      "annual_cvar_95_pct",
      "hhi_concentration",
      "effective_n_assets",
      "sharpe_ratio",
  ]
  st.dataframe(pf_df[show_cols].head(12), use_container_width=True, hide_index=True)

with col_assets:
  st.subheader("4. Simulated Multi-Asset Universe (Student-t)")
  st.dataframe(asset_summary, use_container_width=True, hide_index=True)
