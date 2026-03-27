import numpy as np
from scipy.stats import rankdata, chi2


def compute(y: np.ndarray, xs: dict[str, np.ndarray], alpha: float = 0.05):
    """
    Вычисляет коэффициент конкордации W
    (множественный коэффициент ранговой корреляции)
    между зависимым признаком y и всеми независимыми x1...x5
    согласно пункту 4.1.2.1.3 лабораторной работы.
    """
    n = len(y)
    m = len(xs)  # количество факторных признаков
    m_total = m + 1  # всего ранжируемых последовательностей (y + факторы)

    # 1. Ранжирование всех признаков (y и все x)
    ranks = [rankdata(y)]
    for x in xs.values():
        ranks.append(rankdata(x))
    ranks = np.array(ranks)  # shape: (m_total, n)

    # 2. Сумма рангов для каждой строки (каждого наблюдения)
    R_j = np.sum(ranks, axis=0)  # вектор длины n

    # 3. Сумма квадратов сумм рангов
    sum_Rj2 = np.sum(R_j ** 2)

    # 4. Средняя сумма рангов и её квадрат
    mean_R = np.mean(R_j)
    correction = n * (mean_R ** 2)

    # 5. Коэффициент конкордации W
    numerator = 12 * (sum_Rj2 - correction)
    denominator = (m_total ** 2) * (n ** 3 - n)
    W = numerator / denominator

    # 6. Критическое значение W_α через хи-квадрат (α=0.05)
    df = n - 1
    chi_crit = chi2.ppf(1 - alpha, df=df)
    W_crit = chi_crit / (m_total * (n - 1))

    significant = W > W_crit

    return {
        "W": W,
        "W_crit": W_crit,
        "significant": significant,
        "n": n,
        "m_factors": m,
        "m_total": m_total,
        "chi_crit": chi_crit,
        "df": df,
        "alpha": alpha
    }


def print_results(result: dict) -> None:
    """Красивый вывод результатов коэффициента конкордации"""
    print(f"\n{'─' * 80}")
    print(f" 4.1.2.1.3 Коэффициент конкордации W (множественный ранговый)")
    print(f"{'─' * 80}")
    print(f" Количество наблюдений (n)          : {result['n']:,}")
    print(f" Количество факторных признаков (m) : {result['m_factors']}")
    print(f" Всего ранжируемых последовательностей : {result['m_total']}")
    print(f"")
    print(f" Коэффициент конкордации W         : {result['W']:.5f}")
    print(f" Критическое значение W_α (α={result['alpha']}) : {result['W_crit']:.5f}")
    print(f" χ²_крит (df={result['df']})             : {result['chi_crit']:.2f}")
    print(f"")
    print(f" Значимость связи                   : {'✓ ДА (связь значима)' if result['significant'] else '✗ нет'}")
    print(f"{'─' * 80}")

    if result['W'] > 0.7:
        print(" Интерпретация: Сильное согласие между рангами признаков")
    elif result['W'] > 0.4:
        print(" Интерпретация: Умеренное согласие между рангами признаков")
    else:
        print(" Интерпретация: Слабое согласие между рангами признаков")
    print(f"{'─' * 80}")