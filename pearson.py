"""
modules/pearson.py  —  Раздел 4.1.1.1
Парные коэффициенты корреляции Пирсона между Y и каждым Xj.
"""

import numpy as np
from scipy.stats import t as t_dist


def compute(y: np.ndarray, xs: dict[str, np.ndarray], alpha: float = 0.05) -> list[dict]:
    """
    Для каждого Xj считает:
      1. ȳ, x̄j, sy, sxj  — средние и стандартные отклонения
      2. y·xj             — среднее произведения
      3. r_yxj            — коэффициент Пирсона
      4. r*               — поправка (только при n < 15)
      5. t-статистику и проверку значимости

    Возвращает список словарей — по одному на каждый Xj.
    """
    n      = len(y)
    mean_y = np.mean(y)
    std_y  = np.sqrt(np.mean(y**2) - mean_y**2)
    t_crit = t_dist.ppf(1 - alpha / 2, df=n - 2)

    results = []

    for name, x in xs.items():
        mean_x  = np.mean(x)
        std_x   = np.sqrt(np.mean(x**2) - mean_x**2)
        mean_yx = np.mean(y * x)

        # Коэффициент Пирсона
        r = (mean_yx - mean_y * mean_x) / (std_y * std_x)

        # Поправка при n < 15
        r_adj = r * (1 + (1 - r**2) / (2 * (n - 3))) if n < 15 else r

        # t-статистика
        t_stat = r_adj * np.sqrt((n - 2) / (1 - r_adj**2))

        results.append({
            "name":        name,
            "r":           r,
            "r_adj":       r_adj,
            "t_stat":      t_stat,
            "t_crit":      t_crit,
            "significant": abs(t_stat) > t_crit,
        })

    return results


def print_results(results: list[dict], alpha: float = 0.05) -> None:
    print(f"\n{'─'*65}")
    print(f"  4.1.1.1  Парные коэффициенты корреляции Пирсона  (α={alpha})")
    print(f"{'─'*65}")
    print(f"  {'Признак':<40} {'r':>7} {'r*':>7} {'t':>8} {'значимо':>8}")
    print(f"  {'─'*40} {'─'*7} {'─'*7} {'─'*8} {'─'*8}")

    for res in results:
        flag = "✓ да" if res["significant"] else "✗ нет"
        print(
            f"  {res['name'][:40]:<40}"
            f"  {res['r']:>6.4f}"
            f"  {res['r_adj']:>6.4f}"
            f"  {res['t_stat']:>7.3f}"
            f"  {flag:>8}"
        )

    print(f"\n  t_крит (α={alpha}) = {results[0]['t_crit']:.4f}")