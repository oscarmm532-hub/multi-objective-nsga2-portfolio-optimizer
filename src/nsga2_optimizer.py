import numpy as np
import pandas as pd


def _project_weights(w: np.ndarray, max_weight: float = 0.40) -> np.ndarray:
  """Proyecta pesos al símplex sum(w)=1, 0 <= w_i <= max_weight."""
  w = np.clip(w, 0.0, max_weight)
  if w.sum() <= 1e-12:
    return np.ones_like(w) / len(w)
  w = w / w.sum()
  # Re-recorte iterativo si algún activo supera max_weight tras normalizar
  for _ in range(5):
    over = w > max_weight
    if not np.any(over):
      break
    excess = np.sum(w[over] - max_weight)
    w[over] = max_weight
    under = ~over
    under_sum = np.sum(w[under])
    if under_sum > 1e-12:
      w[under] += excess * (w[under] / under_sum)
  return w / w.sum()


def evaluate_portfolio_objectives(
    weights: np.ndarray,
    returns_matrix: np.ndarray,
    cvar_alpha: float = 0.05,
) -> np.ndarray:
  """Evalúa 3 objetivos a MINIMIZAR: [-AnnualReturn, AnnualCVaR_95, HHI_Concentration]."""
  # returns_matrix: (T, N_assets)
  port_rets = returns_matrix @ weights
  ann_return = float(np.mean(port_rets) * 252.0)

  # CVaR (Expected Shortfall) diario anualizado al nivel 1 - cvar_alpha
  var_cut = np.quantile(port_rets, cvar_alpha)
  tail_losses = -port_rets[port_rets <= var_cut]
  ann_cvar = float(np.mean(tail_losses) * np.sqrt(252.0)) if len(tail_losses) else 0.0

  # Índice Herfindahl-Hirschman (HHI): 1/N (máxima diversificación) a 1.0 (concentrado)
  hhi = float(np.sum(weights**2))

  return np.array([-ann_return, ann_cvar, hhi], dtype=float)


def _dominates(obj_a: np.ndarray, obj_b: np.ndarray) -> bool:
  return bool(np.all(obj_a <= obj_b) and np.any(obj_a < obj_b))


def fast_non_dominated_sort(objs: np.ndarray) -> tuple[list[list[int]], np.ndarray]:
  """Ordenamiento rápido no dominado de Deb et al. (NSGA-II)."""
  n = len(objs)
  domination_count = np.zeros(n, dtype=int)
  dominated_sets: list[list[int]] = [[] for _ in range(n)]
  ranks = np.zeros(n, dtype=int)
  fronts: list[list[int]] = [[]]

  for i in range(n):
    for j in range(i + 1, n):
      if _dominates(objs[i], objs[j]):
        dominated_sets[i].append(j)
        domination_count[j] += 1
      elif _dominates(objs[j], objs[i]):
        dominated_sets[j].append(i)
        domination_count[i] += 1

    if domination_count[i] == 0:
      ranks[i] = 0
      fronts[0].append(i)

  f_idx = 0
  while f_idx < len(fronts) and len(fronts[f_idx]) > 0:
    next_front: list[int] = []
    for p in fronts[f_idx]:
      for q in dominated_sets[p]:
        domination_count[q] -= 1
        if domination_count[q] == 0:
          ranks[q] = f_idx + 1
          next_front.append(q)
    f_idx += 1
    if next_front:
      fronts.append(next_front)

  return fronts, ranks


def compute_crowding_distance(objs: np.ndarray, front: list[int]) -> np.ndarray:
  """Calcula la distancia de apiñamiento (crowding distance) para preservar diversidad en el frente."""
  m_size = len(front)
  distances = np.zeros(m_size, dtype=float)
  if m_size <= 2:
    distances[:] = np.inf
    return distances

  n_obj = objs.shape[1]
  front_objs = objs[front]
  for k in range(n_obj):
    order = np.argsort(front_objs[:, k])
    distances[order[0]] = np.inf
    distances[order[-1]] = np.inf
    f_min = front_objs[order[0], k]
    f_max = front_objs[order[-1], k]
    denom = max(1e-12, f_max - f_min)
    for pos in range(1, m_size - 1):
      distances[order[pos]] += (front_objs[order[pos + 1], k] - front_objs[order[pos - 1], k]) / denom

  return distances


def run_nsga2_portfolio_optimization(
    df_returns: pd.DataFrame,
    pop_size: int = 80,
    n_generations: int = 35,
    mutation_rate: float = 0.25,
    max_weight: float = 0.40,
    seed: int = 42,
) -> dict:
  """Ejecuta NSGA-II sobre los retornos históricos y devuelve el Frente de Pareto óptimo."""
  rng = np.random.default_rng(seed)
  rets = df_returns.to_numpy()
  asset_names = list(df_returns.columns)
  n_assets = len(asset_names)

  # Población inicial Dirichlet aleatoria respetando max_weight
  pop = np.array([
      _project_weights(rng.dirichlet(np.ones(n_assets)), max_weight=max_weight)
      for _ in range(pop_size)
  ])

  def eval_pop(p: np.ndarray) -> np.ndarray:
    return np.array([evaluate_portfolio_objectives(w, rets) for w in p])

  objs = eval_pop(pop)

  for _ in range(n_generations):
    fronts, ranks = fast_non_dominated_sort(objs)
    crowd_all = np.zeros(len(pop), dtype=float)
    for fr in fronts:
      cd = compute_crowding_distance(objs, fr)
      for local_i, global_i in enumerate(fr):
        crowd_all[global_i] = cd[local_i]

    def tournament_select() -> np.ndarray:
      a, b = rng.integers(0, len(pop), size=2)
      if ranks[a] < ranks[b]:
        return pop[a]
      if ranks[b] < ranks[a]:
        return pop[b]
      return pop[a] if crowd_all[a] >= crowd_all[b] else pop[b]

    # Generación de descendencia (cruce aritmético/SBX + mutación gaussiana)
    offspring = []
    while len(offspring) < pop_size:
      p1 = tournament_select()
      p2 = tournament_select()
      alpha = rng.uniform(0.0, 1.0, size=n_assets)
      c1 = alpha * p1 + (1.0 - alpha) * p2
      c2 = (1.0 - alpha) * p1 + alpha * p2

      for child in (c1, c2):
        if rng.random() < mutation_rate:
          child = child + rng.normal(0.0, 0.08, size=n_assets)
        offspring.append(_project_weights(child, max_weight=max_weight))

    offspring_arr = np.array(offspring[:pop_size])
    combined_pop = np.vstack([pop, offspring_arr])
    combined_objs = np.vstack([objs, eval_pop(offspring_arr)])

    # Selección elitista por rango de no-dominancia y crowding distance
    c_fronts, _ = fast_non_dominated_sort(combined_objs)
    next_indices: list[int] = []
    for fr in c_fronts:
      if len(next_indices) + len(fr) <= pop_size:
        next_indices.extend(fr)
      else:
        cd = compute_crowding_distance(combined_objs, fr)
        order = np.argsort(-cd)
        remaining = pop_size - len(next_indices)
        next_indices.extend([fr[i] for i in order[:remaining]])
        break

    pop = combined_pop[next_indices]
    objs = combined_objs[next_indices]

  # Extraer exclusivamente el Frente de Pareto óptimo (Rank 0)
  final_fronts, _ = fast_non_dominated_sort(objs)
  pareto_idx = final_fronts[0]
  pareto_w = pop[pareto_idx]
  pareto_o = objs[pareto_idx]

  ann_vols = np.array([
      float(np.std(rets @ w) * np.sqrt(252.0)) for w in pareto_w
  ])
  ann_rets = -pareto_o[:, 0]
  ann_cvars = pareto_o[:, 1]
  hhis = pareto_o[:, 2]
  eff_n = 1.0 / np.maximum(1e-8, hhis)

  df_pareto = pd.DataFrame({
      "portfolio_id": [f"PF-{i+1:02d}" for i in range(len(pareto_idx))],
      "annual_return_pct": (ann_rets * 100.0).round(2),
      "annual_vol_pct": (ann_vols * 100.0).round(2),
      "annual_cvar_95_pct": (ann_cvars * 100.0).round(2),
      "hhi_concentration": np.round(hhis, 4),
      "effective_n_assets": np.round(eff_n, 2),
      "sharpe_ratio": np.round((ann_rets - 0.035) / np.maximum(1e-6, ann_vols), 3),
  })
  for j, name in enumerate(asset_names):
    df_pareto[name] = np.round(pareto_w[:, j] * 100.0, 2)

  df_pareto = df_pareto.sort_values("sharpe_ratio", ascending=False).reset_index(drop=True)

  # Benchmark 1/N (Equal-Weight)
  eq_w = np.ones(n_assets) / n_assets
  eq_o = evaluate_portfolio_objectives(eq_w, rets)
  eq_vol = float(np.std(rets @ eq_w) * np.sqrt(252.0))
  equal_weight_stats = {
      "annual_return_pct": round(-eq_o[0] * 100.0, 2),
      "annual_vol_pct": round(eq_vol * 100.0, 2),
      "annual_cvar_95_pct": round(eq_o[1] * 100.0, 2),
      "hhi_concentration": round(eq_o[2], 4),
      "sharpe_ratio": round((-eq_o[0] - 0.035) / max(1e-6, eq_vol), 3),
  }

  return {
      "pareto_df": df_pareto,
      "equal_weight": equal_weight_stats,
      "n_pareto_solutions": len(df_pareto),
      "asset_names": asset_names,
  }
