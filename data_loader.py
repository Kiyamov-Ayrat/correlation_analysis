"""
modules/data_loader.py

Загружает CSV и фильтрует только строки «активного бурения»:
  - On Bottom == 1   (долото на забое)
  - ROP > 0          (идёт проходка)
  - WOB > 0          (нагрузка на долото)
  - RPM > 0          (долото вращается)
  - SPP > 0          (насосы работают)
"""

import pandas as pd
import numpy as np


# Имена нужных столбцов (Y и все X)
TARGET = "Rate Of Penetration (ft_per_hr)"

FEATURES = {
    "x1": "Weight on Bit (klbs)",
    "x2": "Rotary RPM (RPM)",
    "x3": "Differential Pressure (psi)",
    "x4": "Rotary Torque (kft_lb)",
    "x5": "Standpipe Pressure (psi)",
}

ON_BOTTOM_COL = "On Bottom (unitless)"


def load_and_filter(csv_path: str) -> pd.DataFrame:
    """
    Возвращает очищенный DataFrame только с нужными столбцами.

    Шаги:
      1. Читаем CSV
      2. Применяем фильтры активного бурения
      3. Убираем NaN / Inf
      4. Оставляем только TARGET + FEATURES
    """

    print(f"\nЧитаем файл: {csv_path}")
    df = pd.read_csv(csv_path, low_memory=False)
    print(f"  Всего строк: {len(df):,}")

    # --- Шаг 1: проверяем что все нужные столбцы есть ---
    needed = [TARGET] + list(FEATURES.values())
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Не найдены столбцы: {missing}")

    # --- Шаг 2: фильтры ---

    # Флаг «на забое» (если столбец есть)
    if ON_BOTTOM_COL in df.columns:
        n_before = len(df)
        df = df[df[ON_BOTTOM_COL] == 1]
        print(f"  On Bottom == 1:  {len(df):,}  (убрано {n_before - len(df):,})")
    else:
        print(f"  Столбец '{ON_BOTTOM_COL}' не найден — пропускаем этот фильтр")

    # ROP > 0
    n_before = len(df)
    df = df[df[TARGET] > 0]
    print(f"  ROP > 0:         {len(df):,}  (убрано {n_before - len(df):,})")

    # WOB > 0
    n_before = len(df)
    df = df[df[FEATURES["x1"]] > 0]
    print(f"  WOB > 0:         {len(df):,}  (убрано {n_before - len(df):,})")

    # RPM > 0
    n_before = len(df)
    df = df[df[FEATURES["x2"]] > 0]
    print(f"  RPM > 0:         {len(df):,}  (убрано {n_before - len(df):,})")

    # SPP > 0
    n_before = len(df)
    df = df[df[FEATURES["x5"]] > 0]
    print(f"  SPP > 0:         {len(df):,}  (убрано {n_before - len(df):,})")

    # --- Шаг 3: убираем NaN и Inf ---
    df = df[needed].copy()
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    n_before = len(df)
    df.dropna(inplace=True)
    print(f"  Убраны NaN/Inf:  {len(df):,}  (убрано {n_before - len(df):,})")

    print(f"\n  Итого для анализа: {len(df):,} наблюдений")

    return df.reset_index(drop=True)