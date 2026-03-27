import numpy as np
from scipy.stats import kendalltau, rankdata


def compute(y: np.ndarray, xs: dict[str, np.ndarray], alpha: float = 0.05):
    """
    Коэффициент ранговой корреляции Кендалла τ
    между y и каждым x_j (пункт 4.1.2.1.2)
    """
    n = len(y)
    results = []

    # Для больших n критическое значение τ_α приближённо:
    # τ_α ≈ u_α * sqrt( (2*(2*n + 5)) / (9*n*(n-1)) )   где u_α ≈ 1.96 для α=0.05
    tau_crit_approx = 1.96 * np.sqrt(2 * (2 * n + 5) / (9 * n * (n - 1)))

    for name, x in xs.items():
        # kendalltau возвращает tau и p-value
        tau, p_value = kendalltau(y, x)

        # t-статистика не используется для Кендалла в лабораторной,
        # вместо неё сравниваем |τ| с критическим значением
        significant = abs(tau) > tau_crit_approx

        results.append({
            "name": name,
            "tau": tau,
            "tau_crit": tau_crit_approx,
            "p_value": p_value,
            "significant": significant,
            "n": n
        })

    return results


def print_results(results: list[dict], alpha: float = 0.05) -> None:
    print(f"\n{'─' * 75}")
    print(f" 4.1.2.1.2 Коэффициенты ранговой корреляции Кендалла τ (α={alpha})")
    print(f"{'─' * 75}")
    print(f" {'Признак':<35} {'τ Кендалла':>12} {'τ_крит':>10} {'значимо':>10}")
    print(f" {'─' * 35} {'─' * 12} {'─' * 10} {'─' * 10}")

    for res in results:
        flag = "✓ да" if res["significant"] else "✗ нет"
        print(f" {res['name']:<35} {res['tau']:12.4f} {res['tau_crit']:10.4f} {flag:>10}")

    print(f"\n Примечание: τ_крит рассчитан приближённо по формуле лабораторной для α={alpha}")
    print(f"{'─' * 75}")