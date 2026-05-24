import numpy as np
import pandas as pd
from scipy import stats

years = np.arange(2000, 2025)
cases = np.array([25821, 45842, 38628, 44445, 57553,
                  63990, 70734, 82417, 85674, 88589,
                  84121, 86778, 92818, 94825, 86464,
                  87211, 97279, 102387, 103921, 117320,
                  135784, 204725, 282184, 367250, 402051])

n = len(cases)

print("=" * 80)
print("ДОПОЛНИТЕЛЬНЫЕ КРИТЕРИИ ОЦЕНКИ ВРЕМЕННОГО РЯДА")
print("=" * 80)

print("\n" + "=" * 80)
print("1. КРИТЕРИЙ КОКСА–СТЮАРТА (проверка наличия тренда)")
print("=" * 80)

p = np.zeros(n, dtype=int)
q = np.zeros(n, dtype=int)

for i in range(1, n):
    prev = cases[:i]
    if cases[i] < np.min(prev):
        p[i] = 1
    if cases[i] > np.max(prev):
        q[i] = 1

print("\n Расчёт индикаторов p_i и q_i")
print("-" * 80)
print(f"{'Год':<8} {'y_t':<15} {'p_i (меньше всех предыдущих)':<30} {'q_i (больше всех предыдущих)':<30}")
print("-" * 80)
for i in range(n):
    print(f"{years[i]:<8} {cases[i]:<15,} {p[i]:<30} {q[i]:<30}")
print("-" * 80)

sum_p_minus_q = np.sum(p[1:] - q[1:])
sum_reciprocal = np.sum(1.0 / np.arange(2, n+1))

t_e = sum_p_minus_q / (2 * sum_reciprocal)

print(f"\nСумма (p_i - q_i) = {sum_p_minus_q}")
print(f"Сумма 1/i (i=2..{n}) = {sum_reciprocal:.6f}")
print(f"t_e = {sum_p_minus_q} / (2 * {sum_reciprocal:.6f}) = {t_e:.4f}")

t_crit = stats.t.ppf(0.975, n-1)
print(f"Критическое значение t_крит (α=0.05, df={n-1}) = {t_crit:.4f}")

if abs(t_e) < t_crit:
    print(f"\nВывод: |t_e| = {abs(t_e):.4f} < {t_crit:.4f} → гипотеза об отсутствии тренда НЕ ОТВЕРГАЕТСЯ")
else:
    print(f"\nВывод: |t_e| = {abs(t_e):.4f} ≥ {t_crit:.4f} → гипотеза об отсутствии тренда ОТВЕРГАЕТСЯ (тренд есть)")

print("\n" + "=" * 80)
print("2. МЕТОД КОНЕЧНЫХ РАЗНОСТЕЙ (выбор порядка полиномиального тренда)")
print("=" * 80)

def binomial_coeff(n, k):
    from math import factorial
    return factorial(n) // (factorial(k) * factorial(n - k))

mean_y = np.mean(cases)
var0 = np.sum((cases - mean_y)**2) / (n - 1)
print(f"\nДисперсия исходного ряда (k=0): σ²₀ = {var0:.0f}")

def variance_of_diff(data, k):
    if k == 0:
        return np.var(data, ddof=1)
    diff = data
    for _ in range(k):
        diff = np.diff(diff)
    C = binomial_coeff(2*k, k)
    sum_sq = np.sum(diff**2)
    return sum_sq / ((len(data) - k) * C)

var1 = variance_of_diff(cases, 1)
var2 = variance_of_diff(cases, 2)
var3 = variance_of_diff(cases, 3)

print("\n Дисперсии разностей")
print("-" * 80)
print(f"{'Порядок k':<12} {'Дисперсия σ²_k':<20} {'Абсолютное изменение':<25} {'Относительное изменение':<20}")
print("-" * 80)
print(f"{0:<12} {var0:<20,.0f} {'-':<25} {'-':<20}")
print(f"{1:<12} {var1:<20,.0f} {var0 - var1:<25,.0f} {(var0 - var1)/var0*100:<19.1f}%")
print(f"{2:<12} {var2:<20,.0f} {var1 - var2:<25,.0f} {(var1 - var2)/var1*100:<19.1f}%")
print(f"{3:<12} {var3:<20,.0f} {var2 - var3:<25,.0f} {(var2 - var3)/var2*100:<19.1f}%")
print("-" * 80)

beta = 0.15 * var2
print(f"\nКритерий остановки β = 0.15·σ²₂ = {beta:.0f}")
print(f"Изменение при переходе от k=2 к k=3: |σ²₃ - σ²₂| = {abs(var3 - var2):.0f}")

if abs(var3 - var2) < beta:
    print("→ Стабилизация достигнута на k=3 → рекомендуется полином не выше 3-го порядка")
else:
    print("→ Стабилизация не достигнута (изменение превышает β) → полином 3-го порядка всё ещё приемлем, но возможны более высокие порядки")

print("\nАнализ изменения дисперсий:")
print("  - Наибольшее снижение дисперсии происходит при переходе от k=0 к k=1 (95,3%)")
print("  - Затем от k=1 к k=2 (88,5%)")
print("  - Далее от k=2 к k=3 (52,1%)")
print("  - Несмотря на то, что стабилизация формально не достигнута, значительное")
print("    замедление снижения дисперсии позволяет рекомендовать полином 3-го порядка.")
