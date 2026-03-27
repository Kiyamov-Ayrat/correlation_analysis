"""
modules/nonparametric.py
Непараметрические коэффициенты корреляции:
  - Коэффициент ранговой корреляции Спирмана
  - Коэффициент ранговой корреляции Кендалла (τ)
  - Коэффициент конкордации (W)
"""

import numpy as np
from scipy import stats
from dataclasses import dataclass


# ─────────────────────────────────────────────────────────────
# Структуры результатов
# ─────────────────────────────────────────────────────────────

@dataclass
class SpearmanResult:
    feature:     str
    rho:         float
    t_stat:      float
    t_crit:      float
    significant: bool


@dataclass
class KendallResult:
    feature:     str
    tau:         float
    tau_crit:    float
    significant: bool


@dataclass
class ConcordanceResult:
    W:           float
    W_crit:      float
    chi2_stat:   float
    significant: bool
    has_ties:    bool


# ─────────────────────────────────────────────────────────────
# Вспомогательные функции
# ─────────────────────────────────────────────────────────────

def _rank_array(arr: np.ndarray) -> np.ndarray:
    """
    Ранжирует массив (средние ранги при совпадениях),
    без изменения порядка элементов.
    """
    return stats.rankdata(arr, method='average')


def _tie_correction(ranks: np.ndarray) -> float:
    """
    T = sum(t^3 - t) для каждой группы совпавших рангов.
    Используется в коэффициенте конкордации.
    """
    _, counts = np.unique(ranks, return_counts=True)
    return float(np.sum(counts ** 3 - counts))


# ─────────────────────────────────────────────────────────────
# 1. Коэффициент Спирмана
# ─────────────────────────────────────────────────────────────

def _spearman_rho(ranks_x: np.ndarray, ranks_y: np.ndarray, n: int) -> float:
    """
    ρ = 1 − (6 * Σd²) / (n*(n²−1))
    где d = rank(xi) − rank(yi)
    """
    d2 = np.sum((ranks_x - ranks_y) ** 2)
    return 1.0 - 6.0 * d2 / (n * (n ** 2 - 1))


def compute_spearman_correlations(
    y:     np.ndarray,
    xs:    dict[str, np.ndarray],
    n:     int,
    alpha: float = 0.05,
) -> list[SpearmanResult]:
    """Спирман между Y и каждым Xi."""
    ranks_y = _rank_array(y)
    t_crit  = stats.t.ppf(1 - alpha / 2, df=n - 2)
    results = []

    for feat, x in xs.items():
        ranks_x = _rank_array(x)
        rho     = _spearman_rho(ranks_x, ranks_y, n)

        denom = 1.0 - rho ** 2
        t     = rho * np.sqrt((n - 2) / denom) if denom > 0 else np.inf
        sig   = abs(t) > t_crit

        results.append(SpearmanResult(
            feature=feat, rho=rho,
            t_stat=float(t), t_crit=t_crit,
            significant=sig,
        ))

    return results


# ─────────────────────────────────────────────────────────────
# 2. Коэффициент Кендалла (τ)
# ─────────────────────────────────────────────────────────────

def _kendall_tau(x: np.ndarray, y: np.ndarray) -> float:
    """
    τ = (P − Q) / (n*(n−1)/2)
    P — число concordant пар, Q — discordant.
    Используем scipy для эффективности на больших данных.
    """
    tau, _ = stats.kendalltau(x, y)
    return float(tau)


def compute_kendall_correlations(
    y:     np.ndarray,
    xs:    dict[str, np.ndarray],
    n:     int,
    alpha: float = 0.05,
) -> list[KendallResult]:
    """
    Кендалл между Y и каждым Xi.
    Критическое значение: |τ| > u_α * sqrt(2(2n+5) / (9n(n−1)))
    """
    from scipy.stats import norm
    u_alpha = norm.ppf(1 - alpha / 2)
    tau_crit = u_alpha * np.sqrt(2.0 * (2 * n + 5) / (9.0 * n * (n - 1)))

    results = []
    for feat, x in xs.items():
        tau = _kendall_tau(x, y)
        sig = abs(tau) > tau_crit
        results.append(KendallResult(
            feature=feat, tau=tau,
            tau_crit=float(tau_crit),
            significant=sig,
        ))

    return results


# ─────────────────────────────────────────────────────────────
# 3. Коэффициент конкордации (W)
# ─────────────────────────────────────────────────────────────

def compute_concordance(
    y:     np.ndarray,
    xs:    dict[str, np.ndarray],
    n:     int,
    alpha: float = 0.05,
) -> ConcordanceResult:
    """
    Коэффициент конкордации Кендалла для m=6 рядов (Y + X1..X5).

    W = 12*(R̃² − (R̂/n)²) / (m²*(n³−n) − m*ΣTj)

    где R̂ = Σ_j R_j,  R̃² = Σ_j R_j²,
    T_j = t_j³ − t_j  (поправка на совпадения в j-й последовательности)

    Значимость: χ² = m*(n−1)*W > χ²_α(n−1)
    """
    all_series = [y] + list(xs.values())
    m = len(all_series)   # = 6

    # Ранжируем каждый ряд отдельно
    ranked = [_rank_array(s) for s in all_series]

    # Суммы рангов по строкам (наблюдениям)
    R = np.sum(ranked, axis=0)   # вектор длины n
    R_hat  = float(np.sum(R))           # общая сумма
    R2_hat = float(np.sum(R ** 2))      # сумма квадратов

    # Поправки на совпадения
    T_list = [_tie_correction(rk) for rk in ranked]
    sum_T  = sum(T_list)
    has_ties = sum_T > 0

    # Формула W
    numerator   = 12.0 * (R2_hat - R_hat ** 2 / n)
    denominator = m ** 2 * (n ** 3 - n) - m * sum_T

    W = numerator / denominator if denominator != 0 else 0.0
    W = max(0.0, min(1.0, W))

    # χ²-статистика и критическое значение
    chi2_stat = m * (n - 1) * W
    chi2_crit = stats.chi2.ppf(1 - alpha, df=n - 1)

    # W_α = (1 / (m*(n−1))) * χ²_α(n−1)
    W_crit    = chi2_crit / (m * (n - 1))
    sig       = W > W_crit

    return ConcordanceResult(
        W=W,
        W_crit=W_crit,
        chi2_stat=chi2_stat,
        significant=sig,
        has_ties=has_ties,
    )


# ─────────────────────────────────────────────────────────────
# Печать результатов
# ─────────────────────────────────────────────────────────────

def print_nonparametric_results(
    spearman_res:  list[SpearmanResult],
    kendall_res:   list[KendallResult],
    concordance_r: ConcordanceResult,
    features:      list[str],
    alpha:         float = 0.05,
) -> None:

    # ── Спирман ──────────────────────────────────────────────
    print(f"\n{'Параметр':<45} {'ρ (Спирман)':>12} {'t':>8} {'t_кр':>7} {'Значим?':>8}")
    print("─" * 85)
    for res in spearman_res:
        name = res.feature[:44]
        sign = "✓ ДА" if res.significant else "✗ НЕТ"
        print(f"{name:<45} {res.rho:>12.4f} {res.t_stat:>8.3f} "
              f"{res.t_crit:>7.3f} {sign:>8}")

    # ── Кендалл ──────────────────────────────────────────────
    print(f"\n{'Параметр':<45} {'τ (Кендалл)':>12} {'τ_кр':>8} {'Значим?':>8}")
    print("─" * 78)
    for res in kendall_res:
        name = res.feature[:44]
        sign = "✓ ДА" if res.significant else "✗ НЕТ"
        print(f"{name:<45} {res.tau:>12.4f} {res.tau_crit:>8.4f} {sign:>8}")

    # ── Конкордация ───────────────────────────────────────────
    print("\n--- Коэффициент конкордации (W) ---")
    ties_note = " (с поправкой на совпадения)" if concordance_r.has_ties else ""
    print(f"  W{ties_note:<30} = {concordance_r.W:.4f}")
    print(f"  W критическое                  = {concordance_r.W_crit:.4f}")
    print(f"  χ²-статистика                  = {concordance_r.chi2_stat:.4f}")
    sign = "✓ ЗНАЧИМ" if concordance_r.significant else "✗ НЕ ЗНАЧИМ"
    print(f"  Результат                      : {sign}")