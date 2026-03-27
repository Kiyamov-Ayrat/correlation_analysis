"""
modules/parametric.py
Параметрические коэффициенты корреляции:
  - Парный коэффициент Пирсона (с поправкой при n < 15)
  - t-статистика и проверка значимости
  - Множественный коэффициент корреляции (через матрицу)
  - Скорректированный R и F-статистика Фишера
"""

import numpy as np
from scipy import stats
from dataclasses import dataclass, field


# ─────────────────────────────────────────────────────────────
# Структуры результатов
# ─────────────────────────────────────────────────────────────

@dataclass
class PearsonResult:
    feature: str
    r:        float   # исходный коэффициент
    r_adj:    float   # скорректированный (при n < 15)
    t_stat:   float
    t_crit:   float
    significant: bool


@dataclass
class MultipleResult:
    R:       float   # множественный R
    R_adj:   float   # скорректированный R
    F_stat:  float
    F_crit:  float
    significant: bool
    corr_matrix: np.ndarray = field(repr=False)


# ─────────────────────────────────────────────────────────────
# Вспомогательные функции
# ─────────────────────────────────────────────────────────────

def _mean(arr: np.ndarray) -> float:
    return float(np.mean(arr))


def _var(arr: np.ndarray) -> float:
    """Дисперсия: (1/n)*sum(x^2) - mean^2"""
    return float(np.mean(arr ** 2) - np.mean(arr) ** 2)


def _std(arr: np.ndarray) -> float:
    return float(np.sqrt(_var(arr)))


def _cov(a: np.ndarray, b: np.ndarray) -> float:
    """Ковариация через средние произведений: mean(a*b) - mean(a)*mean(b)"""
    return float(np.mean(a * b) - np.mean(a) * np.mean(b))


def pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    """Коэффициент корреляции Пирсона по формуле из ЛР."""
    denom = _std(a) * _std(b)
    if denom == 0:
        return 0.0
    return _cov(a, b) / denom


def adjust_r(r: float, n: int) -> float:
    """Поправка Пирсона для малых выборок (n < 15)."""
    if n >= 15:
        return r
    return r * (1.0 + (1.0 - r ** 2) / (2.0 * (n - 3)))


def t_statistic(r: float, n: int) -> float:
    """t-статистика для проверки значимости r."""
    denom = 1.0 - r ** 2
    if denom <= 0:
        return np.inf
    return r * np.sqrt((n - 2) / denom)


# ─────────────────────────────────────────────────────────────
# Основные функции
# ─────────────────────────────────────────────────────────────

def compute_pearson_correlations(
    y: np.ndarray,
    xs: dict[str, np.ndarray],
    n: int,
    alpha: float = 0.05,
) -> list[PearsonResult]:
    """
    Вычисляет парные коэффициенты корреляции Пирсона
    между Y и каждым из X.
    """
    t_crit = stats.t.ppf(1 - alpha / 2, df=n - 2)
    results = []

    for feat, x in xs.items():
        r   = pearson_r(y, x)
        r_a = adjust_r(r, n)
        t   = t_statistic(r_a, n)
        sig = abs(t) > t_crit

        results.append(PearsonResult(
            feature=feat,
            r=r,
            r_adj=r_a,
            t_stat=t,
            t_crit=t_crit,
            significant=sig,
        ))

    return results


def _build_corr_matrix(
    y: np.ndarray,
    xs: dict[str, np.ndarray],
) -> np.ndarray:
    """
    Строит матрицу парных корреляций (6×6):
    [ 1         r_yx1 ... r_yx5  ]
    [ r_x1y    1     ... r_x1x5 ]
    ...
    """
    cols = [y] + list(xs.values())
    m = len(cols)
    mat = np.eye(m)
    for i in range(m):
        for j in range(i + 1, m):
            r = pearson_r(cols[i], cols[j])
            mat[i, j] = r
            mat[j, i] = r
    return mat


def compute_multiple_correlation(
    y: np.ndarray,
    xs: dict[str, np.ndarray],
    n: int,
    alpha: float = 0.05,
) -> MultipleResult:
    """
    Вычисляет множественный коэффициент корреляции R по формуле:
        R = sqrt(1 - |rho| / |rho1|)
    где rho — определитель полной матрицы корреляции,
        rho1 — алгебраическое дополнение элемента (0,0).
    """
    mat = _build_corr_matrix(y, xs)
    k   = len(xs)   # число факторов = 5

    det_full = np.linalg.det(mat)

    # Алгебраическое дополнение M11 — определитель матрицы без 1-й строки и столбца
    minor = np.delete(np.delete(mat, 0, axis=0), 0, axis=1)
    cofactor_11 = np.linalg.det(minor)   # знак (+1)^(1+1) = +1

    if abs(cofactor_11) < 1e-12:
        R = 0.0
    else:
        ratio = abs(det_full) / abs(cofactor_11)
        R = float(np.sqrt(max(0.0, 1.0 - ratio)))

    # Скорректированный R
    R_adj = float(np.sqrt(max(0.0,
        1.0 - (1.0 - R ** 2) * (n - 1) / (n - k - 1)
    )))

    # F-статистика Фишера: числитель = (1/2)*R^2, знаменатель = (1/(n-6))*(1-R^2)
    denom_f = (1.0 - R ** 2) / (n - k - 1)
    F = (R ** 2 / k) / denom_f if denom_f > 0 else np.inf

    # Критическое значение F(k, n-k-1)
    F_crit = stats.f.ppf(1 - alpha, dfn=k, dfd=n - k - 1)
    sig    = F > F_crit

    return MultipleResult(
        R=R,
        R_adj=R_adj,
        F_stat=F,
        F_crit=F_crit,
        significant=sig,
        corr_matrix=mat,
    )


# ─────────────────────────────────────────────────────────────
# Печать результатов
# ─────────────────────────────────────────────────────────────

def print_parametric_results(
    pearson_res:  list[PearsonResult],
    multiple_res: MultipleResult,
    features:     list[str],
    alpha:        float = 0.05,
) -> None:
    """Выводит в консоль таблицу парных и множественного коэффициентов."""

    n = len(pearson_res)
    print(f"\n{'Параметр':<45} {'r':>7} {'r*':>7} {'t':>8} {'t_кр':>7} {'Значим?':>8}")
    print("─" * 85)

    for res in pearson_res:
        name = res.feature[:44]
        sign = "✓ ДА" if res.significant else "✗ НЕТ"
        print(f"{name:<45} {res.r:>7.4f} {res.r_adj:>7.4f} "
              f"{res.t_stat:>8.3f} {res.t_crit:>7.3f} {sign:>8}")

    print("\n--- Множественный коэффициент корреляции ---")
    print(f"  R          = {multiple_res.R:.4f}")
    print(f"  R скорр.   = {multiple_res.R_adj:.4f}")
    print(f"  F-стат.    = {multiple_res.F_stat:.4f}")
    print(f"  F крит.    = {multiple_res.F_crit:.4f}")
    sign = "✓ ЗНАЧИМ" if multiple_res.significant else "✗ НЕ ЗНАЧИМ"
    print(f"  Результат  : {sign}")

    # Матрица корреляции
    print(f"\n  Матрица парных корреляций (Y + X1..X{n}):")
    labels = ["Y"] + [f"X{i+1}" for i in range(n)]
    header = f"{'':>4}" + "".join(f"{l:>8}" for l in labels)
    print(f"  {header}")
    for i, row in enumerate(multiple_res.corr_matrix):
        row_str = "".join(f"{v:>8.3f}" for v in row)
        print(f"  {labels[i]:>4}{row_str}")