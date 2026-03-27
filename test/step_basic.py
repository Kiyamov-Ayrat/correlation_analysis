import numpy as np

from load_data import load_and_prepare_data
from scipy.stats import t

data = load_and_prepare_data()
n = len(data)

def calculate_basic_stats(data):
    """Вычисление выборочных средних и дисперсий"""
    n = len(data)

    # выборочные средние и дисперсии
    y_mean = data['y'].mean()
    x_mean = {f'x{j}': data[f'x{j}'].mean() for j in range(1, 6)}

    y_var = (data['y'] ** 2).mean() - y_mean ** 2
    x_var = {f'x{j}': (data[f'x{j}'] ** 2).mean() - x_mean[f'x{j}'] ** 2 for j in range(1, 6)}

    y_std = np.sqrt(y_var)
    x_std = {f'x{j}': np.sqrt(x_var[f'x{j}']) for j in range(1, 6)}

    return {
        'n': n,
        'y_mean': y_mean,
        'x_mean': x_mean,
        'y_var': y_var,
        'x_var': x_var,
        'y_std': y_std,
        'x_std': x_std
    }

basic_stats = calculate_basic_stats(data)

def calculate_cross_products(data, stats):
    """Вычисление средних произведений y·x_j и парных корреляций"""
    y_mean = stats['y_mean']
    x_mean = stats['x_mean']
    y_std = stats['y_std']
    x_std = stats['x_std']

    yx_mean = {}
    r = {}

    for j in range(1, 6):
        col = f'x{j}'
        yx_mean[col] = (data['y'] * data[col]).mean()
        r[col] = (yx_mean[col] - y_mean * x_mean[col]) / (y_std * x_std[col])

    return yx_mean, r
d = calculate_cross_products(data, basic_stats)
r_yx = d[1]

def calculate_t_statistics(r, n):
    """Вычисление t-статистик для коэффициентов корреляции"""
    t_stat = {}
    for col, r_val in r.items():
        t_stat[col] = np.sqrt(r_val**2 * (n - 2) / (1 - r_val**2))
    return t_stat

stats = calculate_t_statistics(d[1], n)


def check_significance(t_stat, n, alpha=0.05):
    """Проверка значимости коэффициентов корреляции"""
    df = n - 2
    t_crit = t.ppf(1 - alpha / 2, df)

    significance = {}
    for col, t_val in t_stat.items():
        significance[col] = {
            't_stat': t_val,
            'is_significant': abs(t_val) > t_crit,
            't_critical': t_crit
        }

    return significance

check = check_significance(stats, n)
