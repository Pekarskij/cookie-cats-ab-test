"""Cookie Cats. Двусторонние тесты для разности gate_40 − gate_30.

Для запуска нужны Python 3.10+ и библиотеки numpy, pandas, scipy.
Файл Cookie_Cats_cleaned_v01.csv должен лежать рядом со скриптом.


Результаты для Cookie_Cats_cleaned_v01.csv (90 189 игроков, α = 0.05).
На 7-й день удержание в gate_40 ниже на 0.82 п. п. Оба метода дают
p < 0.002. Для 1-го дня статистически значимой разницы не обнаружено.
Среднее число раундов отличается на −1.16, без игрока с 49 854 раундами
разность сокращается до −0.04. Оба 95%-х интервала включают ноль.
"""

from collections.abc import Iterable
from math import inf, sqrt
from numbers import Integral
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import norm


def proportions_test(
    successes1: int,
    n1: int,
    successes2: int,
    n2: int,
    *,
    alternative: Literal["two-sided", "less", "greater"] = "two-sided",
    alpha: float = 0.05,
) -> tuple[float, float, tuple[float, float]]:
    """z-тест равенства долей в двух независимых группах.

    Для каждой группы передайте число успехов и общее число наблюдений.
    Параметр alternative задаёт альтернативную гипотезу:
        "two-sided" — p1 ≠ p2 (по умолчанию)
        "less"      — p1 < p2, интервал от −1 до верхней границы
        "greater"   — p1 > p2, интервал от нижней границы до 1

    Возвращает z, pvalue и доверительный интервал Вальда уровня 1 − alpha
    для разности p1 − p2. Нормальное приближение может быть неточным,
    если в одной из групп мало успехов или неудач.
    """
    if alternative not in ("two-sided", "less", "greater"):
        raise ValueError('Для alternative укажите "two-sided", "less" или "greater".')
    if not 0 < alpha < 1:
        raise ValueError("alpha должна быть строго между 0 и 1.")
    for successes, n in ((successes1, n1), (successes2, n2)):
        if not isinstance(successes, Integral) or not isinstance(n, Integral):
            raise TypeError("Число успехов и размер группы должны быть целыми.")
        if n <= 0 or not 0 <= successes <= n:
            raise ValueError("Требуется n > 0 и 0 ≤ successes ≤ n.")

    p1 = successes1 / n1
    p2 = successes2 / n2
    difference = p1 - p2

    # При H0 обе группы имеют общую долю успехов.
    pooled = (successes1 + successes2) / (n1 + n2)
    if pooled == 0 or pooled == 1:
        raise ValueError("Все исходы одинаковы, z-статистика не определена.")
    se_null = sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    z = difference / se_null
    if alternative == "less":
        pvalue = float(norm.cdf(z))
    elif alternative == "greater":
        pvalue = float(norm.sf(z))
    else:
        pvalue = float(2 * norm.sf(abs(z)))

    # Для интервала оцениваем дисперсию каждой группы отдельно.
    se_diff = sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    tail_probability = alpha / 2 if alternative == "two-sided" else alpha
    margin = float(norm.isf(tail_probability)) * se_diff
    lower = -1.0 if alternative == "less" else difference - margin
    upper = 1.0 if alternative == "greater" else difference + margin
    return z, pvalue, (lower, upper)


def bootstrap(
    x: Iterable[float],
    y: Iterable[float],
    *,
    alternative: Literal["two-sided", "less", "greater"] = "two-sided",
    alpha: float = 0.05,
    n_resamples: int = 10_000,
    seed: int | None = None,
) -> tuple[float, float, tuple[float, float]]:
    """Бутстреп-тест для двух независимых выборок при H0: μx = μy.

    Возвращает разность средних x и y, p-значение и доверительный интервал.
    Для выборок из нулей и единиц разность средних равна разности долей.

    Параметр alternative задаёт альтернативную гипотезу:
        "two-sided" — μx ≠ μy (по умолчанию)
        "less"      — μx < μy
        "greater"   — μx > μy

    Базовый бутстреп-интервал для μx − μy имеет уровень доверия 1 − alpha.
    Для "less" нижняя граница равна −∞, для "greater" верхняя равна +∞.

    n_resamples задаёт число повторений. Укажите seed для воспроизводимости.
    """
    if alternative not in ("two-sided", "less", "greater"):
        raise ValueError('Для alternative укажите "two-sided", "less" или "greater".')
    if not 0 < alpha < 1:
        raise ValueError("Уровень значимости alpha должен быть строго между 0 и 1.")
    if (
        isinstance(n_resamples, bool)
        or not isinstance(n_resamples, (int, np.integer))
        or n_resamples < 1
    ):
        raise ValueError("n_resamples должно быть положительным целым числом.")
    n_resamples = int(n_resamples)

    x = np.fromiter(x, dtype=float)
    y = np.fromiter(y, dtype=float)
    if x.size < 2 or y.size < 2:
        raise ValueError("В каждой выборке должно быть хотя бы два наблюдения.")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Выборки не должны содержать NaN или бесконечность.")
    if np.all(x == x[0]) and np.all(y == y[0]):
        raise ValueError("Обе выборки постоянны, стандартная ошибка равна нулю.")

    difference = float(x.mean() - y.mean())
    rng = np.random.default_rng(seed)
    # В каждой группе генерируем выборки с возвращением порциями для экономии памяти.
    means_x = np.empty(n_resamples)
    means_y = np.empty(n_resamples)
    for values, means in ((x, means_x), (y, means_y)):
        batch_size = max(1, 1_000_000 // values.size)
        for start in range(0, n_resamples, batch_size):
            stop = min(start + batch_size, n_resamples)
            samples = rng.choice(values, size=(stop - start, values.size), replace=True)
            means[start:stop] = samples.mean(axis=1)

    # При H0 распределение разности оцениваем по отклонениям от наблюдаемой разности.
    errors = (means_x - means_y) - difference
    # Поправка +1 исключает нулевое p-значение при конечном числе повторений.
    p_less = (np.count_nonzero(errors <= difference) + 1) / (n_resamples + 1)
    p_greater = (np.count_nonzero(errors >= difference) + 1) / (n_resamples + 1)
    if alternative == "less":
        p = p_less
    elif alternative == "greater":
        p = p_greater
    else:
        p = min(1.0, 2 * min(p_less, p_greater))

    # Базовый интервал получаем вычитанием квантилей ошибки в обратном порядке.
    tail = alpha / 2 if alternative == "two-sided" else alpha
    lower = -inf if alternative == "less" else difference - np.quantile(errors, 1 - tail)
    upper = inf if alternative == "greater" else difference - np.quantile(errors, tail)
    return difference, float(p), (float(lower), float(upper))


path = Path(__file__).resolve().with_name("Cookie_Cats_cleaned_v01.csv")
alpha = 0.05
n_resamples = 10_000
seed = 42
data = pd.read_csv(path)
retention = ("retention_1", "retention_7")
rounds = "sum_gamerounds"

if data.isna().any().any() or not data["userid"].is_unique:
    raise ValueError("Проверьте пропуски и повторяющиеся userid.")
if set(data["version"]) != {"gate_30", "gate_40"}:
    raise ValueError("Ожидались две группы gate_30 и gate_40.")
for metric in retention:
    if not data[metric].isin([0, 1]).all():
        raise ValueError(f"{metric} должна быть бинарной.")

control = data.loc[data["version"] == "gate_30"]
test = data.loc[data["version"] == "gate_40"]
print(f"gate_30: {len(control)}, gate_40: {len(test)}")
print(f"Разность = gate_40 − gate_30. Двусторонние тесты, α = {alpha}.")
print("Для удержания разность и границы ДИ указаны в процентных пунктах.")
print("p-value и интервалы приведены без поправки на множественные проверки.")

# Для удержания сравниваем выводы двух методов на одних и тех же игроках.
# Последний расчёт показывает влияние единственного максимума на среднее.
maximum = data[rounds].max()
for metric, exclude_max in [
    ("retention_1", False), ("retention_7", False),
    (rounds, False), (rounds, True),
]:
    x, y = test[metric], control[metric]
    print(f"\n{metric}", flush=True)
    if exclude_max:
        print(f"Проверка чувствительности без наблюдений с {maximum} раундами")
        x, y = x[x != maximum], y[y != maximum]

    if metric in retention:
        print(f"gate_30 = {y.mean():.3%}, gate_40 = {x.mean():.3%}")
        z, p, (lo, hi) = proportions_test(
            int(x.sum()), len(x), int(y.sum()), len(y), alpha=alpha
        )
        print(f"Тест долей: z = {z:.4f}, p = {p:.6f}, "
              f"ДИ [{100 * lo:.4f}, {100 * hi:.4f}]")
        scale = 100
    else:
        print(f"gate_30 = {y.mean():.4f}, gate_40 = {x.mean():.4f}")
        scale = 1

    diff, p, (lo, hi) = bootstrap(
        x, y, alpha=alpha, n_resamples=n_resamples, seed=seed
    )
    print(f"Бутстреп: разность = {scale * diff:.4f}, p = {p:.6f}, "
          f"ДИ [{scale * lo:.4f}, {scale * hi:.4f}]", flush=True)


