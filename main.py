"""
main.py  —  Лабораторная работа 4
Корреляционный анализ данных бурения.

Запуск:
    python main.py dataset.csv
"""

import sys
import numpy as np

from data_loader import load_and_filter, TARGET, FEATURES
from pearson import compute as pearson_compute, print_results as pearson_print
from multiple import compute as multiple_compute, print_results as multiple_print
from spearman import compute as spearman_compute, print_results as spearman_print
from kendall import compute as kendall_compute, print_results as kendall_print
from concordance import compute as concordance_compute, print_results as concordance_print

CSV_PATH = "C:/Users/User/Desktop/analyse/dataset/minute_aggregated.csv"


def main():
    # --- Загрузка и фильтрация ---
    df = load_and_filter(CSV_PATH)

    y  = df[TARGET].values
    xs = {col: df[col].values for col in FEATURES.values()}

    # --- 4.1.1.1  Парные коэффициенты Пирсона ---
    results = pearson_compute(y, xs)
    pearson_print(results)

    # --- 4.1.1.2 Множественный коэффициент корреляции ---
    multiple_result = multiple_compute(y, xs)
    multiple_print(multiple_result)

    # --- 4.1.2.1 Коэффициент ранговой корреляции Спирмана ---
    spearman_results = spearman_compute(y, xs)
    spearman_print(spearman_results)

    # --- 4.1.2.1.2 Коэффициент ранговой корреляции Кендалла ---
    kendall_results = kendall_compute(y, xs)
    kendall_print(kendall_results)

    # 4.1.2.1.3 Коэффициент конкордации W
    concordance_result = concordance_compute(y, xs)
    concordance_print(concordance_result)

if __name__ == "__main__":
    main()