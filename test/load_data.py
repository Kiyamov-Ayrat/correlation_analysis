import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CSV_FILE   = "C:/Users/User/Desktop/analyse/dataset/minute_aggregated.csv"
CSV_COLUMN = "Rate Of Penetration (ft_per_hr)"

# Параметры фильтрации
VALUE_MIN_ROP = 0.5      # Минимальная скорость проходки (ft/hr)
VALUE_MAX_ROP = 300      # Максимальная скорость проходки (ft/hr)
PUMP_OUTPUT_MIN = 50     # Минимальная производительность насоса (gal/min)

def load_and_prepare_data():
    df = pd.read_csv(CSV_FILE)
    df.replace(-999.25, np.nan, inplace=True)

    y_column = "Rate Of Penetration (ft_per_hr)"

    x_columns = [
        'Weight on Bit (klbs)',           # x1: нагрузка на долото
        'Rotary RPM (RPM)',               # x2: обороты ротора
        'Standpipe Pressure (psi)',       # x3: давление в стояке
        'Rotary Torque (kft_lb)',         # x4: крутящий момент
        'Differential Pressure (psi)'     # x5: дифференциальное давление
    ]

    additional_columns = [
        'Mechanical Specific Energy (ksi)',  # Удельная энергия
        'Depth of Cut (in)',  # Глубина резания
        'Bit RPM (RPM)'  # Реальные обороты долота
    ]

    # Все нужные колонки
    required_columns = [y_column] + x_columns

    # 4. Создаем маску фильтрации (только бурение на забое)
    mask = pd.Series(True, index=df.index)

    # Фильтр: только когда на забое (On Bottom)
    if "On Bottom (unitless)" in df.columns:
        mask &= df["On Bottom (unitless)"] == 1

    # Фильтр: насосы работают
    if "Total Pump Output (gal_per_min)" in df.columns:
        mask &= df["Total Pump Output (gal_per_min)"] > PUMP_OUTPUT_MIN

    # Фильтр: удаляем строки с пропусками в нужных колонках
    mask &= df[required_columns].notna().all(axis=1)

    # 5. Применяем фильтры
    df_filtered = df.loc[mask].copy()

    # 6. Фильтруем ROP по диапазону
    rop_before = len(df_filtered)
    df_filtered = df_filtered[
        (df_filtered[y_column] >= VALUE_MIN_ROP) &
        (df_filtered[y_column] <= VALUE_MAX_ROP)
        ]

    # 7. Выбираем нужные колонки
    data = df_filtered[required_columns].copy()

    # Переименовываем для удобства
    data.columns = ['y', 'x1', 'x2', 'x3', 'x4', 'x5']

    for col in ['y', 'x1', 'x2', 'x3', 'x4', 'x5']:
        Q1 = data[col].quantile(0.25)
        Q3 = data[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        outliers = data[(data[col] < lower_bound) | (data[col] > upper_bound)]

    return data

#
# def quick_visual_check(data):
#     """
#     Быстрая визуальная проверка данных
#     """
#     print("\n" + "=" * 60)
#     print("ВИЗУАЛЬНАЯ ПРОВЕРКА")
#     print("=" * 60)
#
#     # График распределения ROP
#     fig, axes = plt.subplots(2, 3, figsize=(15, 10))
#
#     # Гистограмма ROP
#     axes[0, 0].hist(data['y'], bins=50, edgecolor='black', alpha=0.7)
#     axes[0, 0].set_title('Распределение ROP (y)')
#     axes[0, 0].set_xlabel('ROP (ft/hr)')
#     axes[0, 0].set_ylabel('Частота')
#
#     # Scatter plots: y vs x1, y vs x2
#     axes[0, 1].scatter(data['x1'], data['y'], alpha=0.3, s=1)
#     axes[0, 1].set_title('ROP vs WOB (x1)')
#     axes[0, 1].set_xlabel('WOB (klbs)')
#     axes[0, 1].set_ylabel('ROP (ft/hr)')
#
#     axes[0, 2].scatter(data['x2'], data['y'], alpha=0.3, s=1)
#     axes[0, 2].set_title('ROP vs RPM (x2)')
#     axes[0, 2].set_xlabel('RPM')
#     axes[0, 2].set_ylabel('ROP (ft/hr)')
#
#     axes[1, 0].scatter(data['x3'], data['y'], alpha=0.3, s=1)
#     axes[1, 0].set_title('ROP vs SPP (x3)')
#     axes[1, 0].set_xlabel('SPP (psi)')
#     axes[1, 0].set_ylabel('ROP (ft/hr)')
#
#     axes[1, 1].scatter(data['x4'], data['y'], alpha=0.3, s=1)
#     axes[1, 1].set_title('ROP vs Torque (x4)')
#     axes[1, 1].set_xlabel('Torque (kft_lb)')
#     axes[1, 1].set_ylabel('ROP (ft/hr)')
#
#     axes[1, 2].scatter(data['x5'], data['y'], alpha=0.3, s=1)
#     axes[1, 2].set_title('ROP vs Diff Pressure (x5)')
#     axes[1, 2].set_xlabel('Diff Pressure (psi)')
#     axes[1, 2].set_ylabel('ROP (ft/hr)')
#
#     plt.tight_layout()
#     plt.show()
#
#     # Корреляционная матрица
#     plt.figure(figsize=(10, 8))
#     corr_matrix = data.corr()
#     # sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0,
#     #             fmt='.2f', square=True, cbar_kws={"shrink": 0.8})
#     plt.title('Корреляционная матрица')
#     plt.tight_layout()
#     plt.show()
#
#     return corr_matrix
#
#
# if __name__ == "__main__":
#     # Загружаем и подготавливаем данные
#     data = load_and_prepare_data()
#
#     # Проверяем, что данных достаточно для анализа
#     if len(data) < 30:
#         print("\n⚠️ ПРЕДУПРЕЖДЕНИЕ: Слишком мало данных для корреляционного анализа!")
#         print(f"   Требуется минимум 30 строк, получено {len(data)}")
#     else:
#         print(f"\n✓ Данные готовы для анализа (n = {len(data)})")
#
#         # Визуальная проверка
#         corr_matrix = quick_visual_check(data)
#
#         # Выводим парные корреляции
#         print("\n" + "=" * 60)
#         print("ПАРНЫЕ КОРРЕЛЯЦИИ (Пирсона)")
#         print("=" * 60)
#         for col in ['x1', 'x2', 'x3', 'x4', 'x5']:
#             r = corr_matrix.loc['y', col]
#             strength = ""
#             if abs(r) >= 0.7:
#                 strength = "сильная"
#             elif abs(r) >= 0.5:
#                 strength = "средняя"
#             elif abs(r) >= 0.3:
#                 strength = "слабая"
#             else:
#                 strength = "очень слабая"
#
#             direction = "прямая" if r > 0 else "обратная"
#             print(f"  r(y, {col}) = {r:.3f} → {strength} {direction} связь")
#