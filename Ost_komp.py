import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import statsmodels.api as sm

years = np.arange(2000, 2025)
cases = np.array([25821, 45842, 38628, 44445, 57553,
                  63990, 70734, 82417, 85674, 88589,
                  84121, 86778, 92818, 94825, 86464,
                  87211, 97279, 102387, 103921, 117320,
                  135784, 204725, 282184, 367250, 402051])

n = len(cases)
t = np.arange(1, n + 1)

coef = np.polyfit(t, cases, 3)
trend = np.polyval(coef, t)
residuals = cases - trend

R_mean = np.mean(residuals)
R_std = np.std(residuals, ddof=1)
print("=" * 70)
print("ОЦЕНКА ОСТАТОЧНОЙ КОМПОНЕНТЫ")
print("=" * 70)
print(f"\nСреднее остатков: {R_mean:.4f}")
print(f"СКО остатков: {R_std:.4f}")

print("\n" + "=" * 70)
print("КРИТЕРИЙ СЕРИЙ (случайность колебаний)")
print("=" * 70)

med = np.median(residuals)
signs = np.where(residuals > med, '+', '-')
sign_str = ''.join(signs)
series = [s for s in sign_str.split('+-') if s]
series_count = len(series)
max_series_len = max(len(s) for s in series)

print(f"Медиана остатков: {med:.2f}")
print(f"Знаки: {sign_str}")
print(f"Количество серий: {series_count}")
print(f"Максимальная длина серии: {max_series_len}")

K_crit = int(3.3 * (np.log10(n) + 1))
N_crit = int(0.5 * (n + 1 - 1.96 * np.sqrt(n - 1)))
print(f"\nКритические значения: K_крит={K_crit}, N_крит={N_crit}")

if max_series_len < K_crit and series_count > N_crit:
    print("Вывод: случайность остатков ПОДТВЕРЖДАЕТСЯ")
else:
    print("Вывод: случайность остатков НЕ ПОДТВЕРЖДАЕТСЯ")

print("\n" + "=" * 70)
print(" КРИТЕРИЙ ПОВОРОТНЫХ ТОЧЕК")
print("=" * 70)

p = 0
for i in range(1, n-1):
    if (residuals[i] > residuals[i-1] and residuals[i] > residuals[i+1]) or \
       (residuals[i] < residuals[i-1] and residuals[i] < residuals[i+1]):
        p += 1

p_exp = 2/3 * (n - 2)
sigma_p = np.sqrt((16*n - 29) / 90)
p_crit = p_exp - 1.96 * sigma_p

print(f"Количество поворотных точек: p = {p}")
print(f"Ожидаемое количество: E(p) = {p_exp:.2f}")
print(f"Нижняя граница (α=0.05): p_крит = {p_crit:.2f}")

if p > p_crit:
    print("Вывод: случайность остатков ПОДТВЕРЖДАЕТСЯ")
else:
    print("Вывод: случайность остатков НЕ ПОДТВЕРЖДАЕТСЯ")

print("\n" + "=" * 70)
print("КРИТЕРИЙ АСИММЕТРИИ И ЭКСЦЕССА (нормальность)")
print("=" * 70)

m2 = np.mean(residuals**2)
m3 = np.mean(residuals**3)
m4 = np.mean(residuals**4)

A = m3 / (m2 ** 1.5)
E = m4 / (m2 ** 2)

sigma_A = np.sqrt(6 * (n-2) / ((n+1)*(n+3)))
sigma_E = np.sqrt(24 * n * (n-2) * (n-3) / ((n+1)**2 * (n+3) * (n+5)))

print(f"Асимметрия A = {A:.4f}")
print(f"Эксцесс E = {E:.4f}")
print(f"σ_A = {sigma_A:.4f}, σ_E = {sigma_E:.4f}")

cond_A = abs(A) < 1.5 * sigma_A
cond_E = abs(E + 6/(n+1)) < 1.5 * sigma_E

print(f"Условие по асимметрии: {'выполняется' if cond_A else 'не выполняется'}")
print(f"Условие по эксцессу: {'выполняется' if cond_E else 'не выполняется'}")

if cond_A and cond_E:
    print("Вывод: распределение остатков соответствует нормальному")
else:
    print("Вывод: распределение остатков НЕ соответствует нормальному")

print("\n" + "=" * 70)
print("RS-КРИТЕРИЙ (проверка нормальности)")
print("=" * 70)

R_range = np.max(residuals) - np.min(residuals)
Z_RS = R_range / R_std

RS_low, RS_high = 3.8, 5.1
print(f"Размах остатков: {R_range:.2f}")
print(f"СКО остатков: {R_std:.2f}")
print(f"RS = {Z_RS:.4f}")
print(f"Критический интервал: [{RS_low}, {RS_high}]")

if RS_low < Z_RS < RS_high:
    print("Вывод: распределение остатков соответствует нормальному")
else:
    print("Вывод: распределение остатков НЕ соответствует нормальному")

print("\n" + "=" * 70)
print(" t-КРИТЕРИЙ СТЬЮДЕНТА (матожидание остатков = 0)")
print("=" * 70)

t_stat = R_mean / (R_std / np.sqrt(n))
t_crit = stats.t.ppf(0.975, n-1)

print(f"t-статистика: {t_stat:.4f}")
print(f"Критическое значение (α=0.05, df={n-1}): {t_crit:.4f}")

if abs(t_stat) < t_crit:
    print("Вывод: математическое ожидание остатков равно нулю")
else:
    print("Вывод: математическое ожидание остатков отличается от нуля")

print("\n" + "=" * 70)
print(" КРИТЕРИЙ ДАРБИНА–УОТСОНА (независимость уровней)")
print("=" * 70)

dw = np.sum(np.diff(residuals)**2) / np.sum(residuals**2)
dw_prime = dw if dw < 2 else 4 - dw

d1, d2 = 1.04, 1.77
print(f"Статистика Дарбина–Уотсона: d = {dw:.4f}")
print(f"d' = {dw_prime:.4f}")
print(f"Критические границы: d1={d1}, d2={d2}")

if dw_prime < d1:
    print("Вывод: положительная автокорреляция (независимость НЕ подтверждается)")
elif dw_prime > d2:
    print("Вывод: автокорреляция отсутствует (независимость подтверждается)")
else:
    print("Вывод: зона неопределённости, требуется дополнительный анализ")

print("\n" + "=" * 70)
print("СВОДНАЯ ТАБЛИЦА РЕЗУЛЬТАТОВ")
print("=" * 70)

def result_text(cond):
    return "подтверждается" if cond else "не подтверждается"

res_series = (max_series_len < K_crit and series_count > N_crit)
res_peaks = (p > p_crit)
res_norm_AE = (cond_A and cond_E)
res_norm_RS = (RS_low < Z_RS < RS_high)
res_t = (abs(t_stat) < t_crit)
if dw_prime < d1:
    res_dw = "не подтверждается (положительная автокорреляция)"
elif dw_prime > d2:
    res_dw = "подтверждается"
else:
    res_dw = "неопределённо"

print("\n{:<35} {:<25} {}".format("Критерий", "Проверяемое свойство", "Результат"))
print("-" * 80)
print("{:<35} {:<25} {}".format("Критерий серий", "Случайность", result_text(res_series)))
print("{:<35} {:<25} {}".format("Критерий поворотных точек", "Случайность", result_text(res_peaks)))
print("{:<35} {:<25} {}".format("Асимметрия и эксцесс", "Нормальность", result_text(res_norm_AE)))
print("{:<35} {:<25} {}".format("RS-критерий", "Нормальность", result_text(res_norm_RS)))
print("{:<35} {:<25} {}".format("t-критерий Стьюдента", "Матожидание = 0", result_text(res_t)))
print("{:<35} {:<25} {}".format("Дарбина–Уотсона", "Независимость", res_dw))

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

ax = axes[0,0]
colors = ['green' if r >= 0 else 'red' for r in residuals]
ax.bar(years, residuals, color=colors, edgecolor='black', alpha=0.7)
ax.axhline(0, color='black', linewidth=1)
ax.axhline(med, color='blue', linestyle='--', label=f'Медиана = {med:.0f}')
ax.set_title("Остатки по годам")
ax.set_xlabel("Год")
ax.set_ylabel("Остатки")
ax.legend()
ax.grid(True, linestyle='--', alpha=0.5)

ax = axes[0,1]
ax.hist(residuals, bins=8, density=True, alpha=0.7, color='steelblue', edgecolor='black')
x = np.linspace(min(residuals), max(residuals), 200)
ax.plot(x, stats.norm.pdf(x, R_mean, R_std), 'r-', linewidth=2, label='Нормальное распределение')
ax.set_title("Гистограмма остатков")
ax.set_xlabel("Остатки")
ax.set_ylabel("Плотность")
ax.legend()
ax.grid(True, linestyle='--', alpha=0.5)

ax = axes[1,0]
stats.probplot(residuals, dist="norm", plot=ax)
ax.set_title("QQ-plot остатков")
ax.grid(True, linestyle='--', alpha=0.5)

ax = axes[1,1]
sm.graphics.tsa.plot_acf(residuals, lags=12, ax=ax, alpha=0.05)
ax.set_title("Автокорреляционная функция остатков")
ax.set_xlabel("Лаг")
ax.set_ylabel("Автокорреляция")
ax.grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.show()
