import numpy as np
import pandas as pd

ASSET_NAMES = [
    "US Tech Equities",
    "Emerging Markets",
    "US Treasuries 10Y",
    "Gold Spot",
    "Commodities Basket",
    "Bitcoin / Digital",
    "Global REITs",
    "Corp IG Bonds",
]


def generate_multi_asset_returns(
    n_days: int = 756,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
  """Genera retornos diarios correlacionados con colas pesadas (Student-t) para 8 clases de activos."""
  rng = np.random.default_rng(seed)

  # Retornos anuales esperados (media) y volatilidades anuales realistas
  annual_mu = np.array([0.14, 0.11, 0.042, 0.075, 0.085, 0.28, 0.09, 0.055])
  annual_vol = np.array([0.24, 0.22, 0.07, 0.14, 0.18, 0.58, 0.19, 0.09])

  daily_mu = annual_mu / 252.0
  daily_vol = annual_vol / np.sqrt(252.0)

  # Matriz de correlación macroeconómica multi-activo
  corr = np.array([
      [1.00, 0.68, -0.22, 0.05, 0.22, 0.45, 0.60, 0.18],
      [0.68, 1.00, -0.15, 0.14, 0.38, 0.36, 0.55, 0.22],
      [-0.22, -0.15, 1.00, 0.28, -0.12, -0.08, 0.10, 0.62],
      [0.05, 0.14, 0.28, 1.00, 0.42, 0.18, 0.16, 0.20],
      [0.22, 0.38, -0.12, 0.42, 1.00, 0.21, 0.25, 0.08],
      [0.45, 0.36, -0.08, 0.18, 0.21, 1.00, 0.28, 0.04],
      [0.60, 0.55, 0.10, 0.16, 0.25, 0.28, 1.00, 0.32],
      [0.18, 0.22, 0.62, 0.20, 0.08, 0.04, 0.32, 1.00],
  ])

  cov_daily = np.outer(daily_vol, daily_vol) * corr
  L = np.linalg.cholesky(cov_daily)

  # Ruido multivariado de colas pesadas (Student-t df=5) escalado a varianza unitaria
  df_t = 5.0
  z_raw = rng.standard_normal(size=(n_days, len(ASSET_NAMES)))
  chi2_draws = rng.chisquare(df_t, size=(n_days, 1))
  t_scaled = (z_raw / np.sqrt(chi2_draws / df_t)) * np.sqrt((df_t - 2.0) / df_t)

  returns_arr = daily_mu + (t_scaled @ L.T)
  dates = pd.bdate_range(end="2026-12-18", periods=n_days)
  df_returns = pd.DataFrame(returns_arr, index=dates, columns=ASSET_NAMES)

  # Estadísticas resumen anualizadas por activo
  summary = pd.DataFrame({
      "asset": ASSET_NAMES,
      "annual_return_pct": (df_returns.mean() * 252.0 * 100.0).round(2).values,
      "annual_vol_pct": (df_returns.std() * np.sqrt(252.0) * 100.0).round(2).values,
  })
  summary["sharpe_ratio"] = (
      (summary["annual_return_pct"] - 3.5) / np.maximum(1e-6, summary["annual_vol_pct"])
  ).round(2)

  return df_returns, summary
