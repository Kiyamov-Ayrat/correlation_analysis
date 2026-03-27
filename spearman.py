import numpy as np
from scipy.stats import rankdata, t as t_dist


def compute(y: np.ndarray, xs: dict[str, np.ndarray], alpha: float = 0.05):
    """
    Вычисляет коэффициенты ранговой корреляции Спирмана
    между y и каждым x_j (пункт 4.1.2.1 лабораторной)
    """
    n = len(y)
    t_crit = t_dist.ppf(1 - alpha / 2, df=n - 2)

    # Ранжируем y один раз
    rank_y = rankdata(y)  # scipy автоматически обрабатывает ties (средние ранги)

    results = []
    for name, x in xs.items():
        rank_x = rankdata(x)

        # Коэффициент Спирмана
        # Формула: ρ = 1 - 6 * sum(d²) / (n*(n²-1))
        d = rank_y - rank_x
        sum_d2 = np.sum(d ** 2)
        rho = 1 - (6 * sum_d2) / (n * (n ** 2 - 1))

        # t-статистика
        if abs(rho) < 1.0:
            t_stat = rho * np.sqrt((n - 2) / (1 - rho ** 2))
        else:
            t_stat = np.inf if rho > 0 else -np.inf

        significant = abs(t_stat) > t_crit

        results.append({
            "name": name,
            "rho": rho,
            "t_stat": t_stat,
            "t_crit": t_crit,
            "significant": significant,
            "n": n
        })

    return results


def print_results(results: list[dict], alpha: float = 0.05) -> None:
    print(f"\n{'─' * 70}")
    print(f" 4.1.2.1 Коэффициенты ранговой корреляции Спирмана (α={alpha})")
    print(f"{'─' * 70}")
    print(f" {'Признак':<35} {'ρ Спирмана':>12} {'t-статистика':>12} {'значимо':>10}")
    print(f" {'─' * 35} {'─' * 12} {'─' * 12} {'─' * 10}")

    for res in results:
        flag = "✓ да" if res["significant"] else "✗ нет"
        print(f" {res['name']:<35} {res['rho']:12.4f} {res['t_stat']:12.3f} {flag:>10}")

    print(f"\n t_крит (α={alpha}, df={results[0]['n'] - 2}) = {results[0]['t_crit']:.4f}")
    print(f"{'─' * 70}")