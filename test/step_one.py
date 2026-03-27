from load_data import load_and_prepare_data
from step_basic import basic_stats, check, r_yx
import numpy as np

data = load_and_prepare_data()


def calculate_correlations_between_x(data, stats):
    """Парные корреляции между независимыми признаками x_i и x_j"""
    x_mean = stats['x_mean']
    x_std = stats['x_std']
    r_xx = {}

    for i in range(1, 6):
        for j in range(i + 1, 6):
            xi = f'x{i}'
            xj = f'x{j}'

            xi_xj_mean = (data[xi] * data[xj]).mean()
            r_xx[f'r(x{i},x{j})'] = (xi_xj_mean - x_mean[xi] * x_mean[xj]) / (x_std[xi] * x_std[xj])

    return r_xx


# Использование:
r_xx = calculate_correlations_between_x(data, basic_stats)

# print("Парные корреляции между x:")
# for key, val in r_xx.items():
#     print(f"{key} = {val:.4f}")


def calculate_multiple_correlation(r_yx, r_xx):
    """
    Вычисление множественного коэффициента корреляции
    r_yx: словарь с корреляциями y с x1...x5 (например, {'x1': 0.5, ...})
    r_xx: словарь с корреляциями между x (например, {'x1,x2': 0.3, ...})
    """
    # Строим корреляционную матрицу 6x6 (y + x1...x5)
    # Порядок: y, x1, x2, x3, x4, x5

    # Создаем пустую матрицу 6x6
    R = np.ones((6, 6))

    # Заполняем корреляции y с x
    for j in range(1, 6):
        R[0][j] = r_yx[f'x{j}']
        R[j][0] = r_yx[f'x{j}']

    # Заполняем корреляции между x
    for i in range(1, 6):
        for j in range(i + 1, 6):
            key1 = f'x{i},x{j}'
            key2 = f'x{j},x{i}'

            if key1 in r_xx:
                val = r_xx[key1]
            elif key2 in r_xx:
                val = r_xx[key2]
            else:
                # Если нет ни того, ни другого, считаем корреляцию = 0
                val = 0

            R[i][j] = val
            R[j][i] = val

    # Определитель полной матрицы
    det_R = np.linalg.det(R)

    # Алгебраическое дополнение элемента ρ11 (удаляем 1-ю строку и 1-й столбец)
    R1 = R[1:, 1:]  # подматрица без y
    det_R1 = np.linalg.det(R1)

    # Множественный коэффициент корреляции
    R_multiple = np.sqrt(1 - det_R / det_R1)

    return R_multiple, det_R, det_R1


# ============================================================================
# ВЫВОД ИТОГОВЫХ РЕЗУЛЬТАТОВ
# ============================================================================

print("\n" + "=" * 70)
print("ИТОГОВЫЕ РЕЗУЛЬТАТЫ КОРРЕЛЯЦИОННОГО АНАЛИЗА")
print("=" * 70)

# 1. Парные корреляции y с x
print("\n[1] Парные корреляции Пирсона (y с x):")
print("-" * 50)
for j in range(1, 6):
    col = f'x{j}'
    print(f"  r(y,{col}) = {r_yx[col]:.6f}")

# 2. t-статистики и значимость
print("\n[2] Проверка значимости:")
print("-" * 50)
for j in range(1, 6):
    col = f'x{j}'
    sig = check[col]
    print(f"  {col}: t = {sig['t_stat']:.4f}, t_крит = {sig['t_critical']:.4f} → {'ЗНАЧИМ' if sig['is_significant'] else 'НЕ ЗНАЧИМ'}")

# 3. Корреляции между x
print("\n[3] Корреляции между независимыми признаками:")
print("-" * 50)
for key, val in r_xx.items():
    print(f"  {key} = {val:.4f}")

# 4. Множественный коэффициент корреляции
R_multiple, det_R, det_R1 = calculate_multiple_correlation(r_yx, r_xx)

print("\n[4] Множественный коэффициент корреляции:")
print("-" * 50)
print(f"  Определитель матрицы ρ = {det_R:.6f}")
print(f"  Определитель ρ₁ = {det_R1:.6f}")
print(f"  Множественный коэффициент R = {R_multiple:.6f}")
print(f"  Коэффициент детерминации R² = {R_multiple**2:.6f}")