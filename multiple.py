import numpy as np
from scipy.stats import f as f_dist


def compute(y: np.ndarray, xs: dict[str, np.ndarray], alpha: float = 0.05):
    """
    Вычисляет множественный коэффициент корреляции R_y|x1..x5
    согласно формуле лабораторной работы (пункт 4.1.1.2)

    Возвращает словарь с результатами.
    """
    n = len(y)
    k = len(xs)  # количество факторов (должно быть 5)
    feature_names = list(xs.keys())

    # 1. Средние и стандартные отклонения
    mean_y = np.mean(y)
    var_y = np.mean(y ** 2) - mean_y ** 2
    std_y = np.sqrt(var_y)

    means_x = {name: np.mean(x) for name, x in xs.items()}
    stds_x = {name: np.sqrt(np.mean(x ** 2) - means_x[name] ** 2) for name, x in xs.items()}

    # 2. Матрица парных коэффициентов корреляции (6x6)
    # Порядок: [y, x1, x2, x3, x4, x5]
    corr_matrix = np.eye(k + 1)

    # Корреляции y с каждым xj
    for i, (name, x) in enumerate(xs.items(), 1):
        mean_yx = np.mean(y * x)
        r_yxj = (mean_yx - mean_y * means_x[name]) / (std_y * stds_x[name])
        corr_matrix[0, i] = r_yxj
        corr_matrix[i, 0] = r_yxj

    # Парные корреляции между x_i и x_j (i < j)
    for i in range(k):
        name_i = feature_names[i]
        for j in range(i + 1, k):
            name_j = feature_names[j]
            mean_xixj = np.mean(xs[name_i] * xs[name_j])
            r_xixj = (mean_xixj - means_x[name_i] * means_x[name_j]) / (stds_x[name_i] * stds_x[name_j])
            corr_matrix[i + 1, j + 1] = r_xixj
            corr_matrix[j + 1, i + 1] = r_xixj

    # 3. Определитель всей матрицы |ρ|
    det_rho = np.linalg.det(corr_matrix)

    # 4. Алгебраическое дополнение элемента ρ11 (минор без первой строки и столбца)
    minor_matrix = corr_matrix[1:, 1:]  # удаляем первую строку и первый столбец
    det_minor = np.linalg.det(minor_matrix)

    # 5. Множественный коэффициент корреляции
    R2 = 1 - det_rho / det_minor
    R = np.sqrt(R2) if R2 > 0 else 0.0

    # 6. Скорректированный множественный коэффициент корреляции
    R_adj = np.sqrt(1 - (1 - R2) * (n - 1) / (n - k - 1)) if n > k + 1 else R

    # 7. Статистика Фишера
    F_stat = (R2 / k) / ((1 - R2) / (n - k - 1))

    # 8. Критическое значение F
    f_crit = f_dist.ppf(1 - alpha, dfn=k, dfd=n - k - 1)

    # 9. Значимость
    significant = F_stat > f_crit

    return {
        "R": R,
        "R2": R2,
        "R_adj": R_adj,
        "F_stat": F_stat,
        "F_crit": f_crit,
        "significant": significant,
        "n": n,
        "k": k,
        "corr_matrix": corr_matrix,  # для отладки/проверки
        "det_rho": det_rho,
        "det_minor": det_minor
    }


def print_results(result: dict, alpha: float = 0.05) -> None:
    """Красивый вывод результатов множественной корреляции"""
    print(f"\n{'─' * 75}")
    print(f" 4.1.1.2 Множественный коэффициент корреляции (α={alpha})")
    print(f"{'─' * 75}")
    print(f" Множественный R          : {result['R']:.4f}")
    print(f" R²                       : {result['R2']:.4f}")
    print(f" Скорректированный R̄     : {result['R_adj']:.4f}")
    print(f" Статистика Фишера F      : {result['F_stat']:.3f}")
    print(f" F_крит (df1={result['k']}, df2={result['n'] - result['k'] - 1}) : {result['F_crit']:.3f}")
    print(f" Значимость               : {'✓ ДА (связь значима)' if result['significant'] else '✗ нет'}")
    print(f"{'─' * 75}")

    # Дополнительно можно вывести матрицу парных корреляций
    print("\n Матрица парных коэффициентов корреляции:")
    names = ['Y'] + list(result.get('corr_matrix', np.zeros((6, 6)))[0, 1:].argsort())  # упрощённо
    # Лучше просто вывести числовую матрицу
    np.set_printoptions(precision=4, suppress=True)
    print(result['corr_matrix'])