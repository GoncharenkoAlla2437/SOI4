import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

years = np.arange(2000, 2025)
cases = np.array([25821, 45842, 38628, 44445, 57553,
                  63990, 70734, 82417, 85674, 88589,
                  84121, 86778, 92818, 94825, 86464,
                  87211, 97279, 102387, 103921, 117320,
                  135784, 204725, 282184, 367250, 402051])

n = len(cases)

def mse(actual, predicted):
    return np.mean((np.array(actual) - np.array(predicted)) ** 2)

def mae(actual, predicted):
    return np.mean(np.abs(np.array(actual) - np.array(predicted)))

def rmse(actual, predicted):
    return np.sqrt(mse(actual, predicted))

def mape(actual, predicted):
    actual = np.array(actual)
    predicted = np.array(predicted)
    mask = actual != 0
    return np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100

print("=" * 70)
print("ПРОВЕРКА НАЛИЧИЯ ТРЕНДА (критерий Уэлча)")
print("=" * 70)

n1, n2 = 13, 12
y1, y2 = cases[:n1], cases[n1:]

mean1, mean2 = np.mean(y1), np.mean(y2)
var1, var2 = np.var(y1, ddof=1), np.var(y2, ddof=1)

print(f"Первая часть (2000-2012): n1={n1}, среднее={mean1:.0f}, дисперсия={var1:.0f}")
print(f"Вторая часть (2013-2024): n2={n2}, среднее={mean2:.0f}, дисперсия={var2:.0f}")

t_stat = abs(mean1 - mean2) / np.sqrt(var1 / n1 + var2 / n2)
df_num = (var1 / n1 + var2 / n2) ** 2
df_den = ((var1 / n1) ** 2 / (n1 - 1) + (var2 / n2) ** 2 / (n2 - 1))
df = df_num / df_den
t_crit = stats.t.ppf(0.975, df)

print(f"\nt-статистика = {t_stat:.4f}")
print(f"Степени свободы = {df:.2f}")
print(f"Критическое значение t_крит (α=0.05) = {t_crit:.4f}")
print("-" * 50)
if t_stat > t_crit:
    print("ВЫВОД: t_stat > t_крит → тренд статистически значим")
else:
    print("ВЫВОД: t_stat ≤ t_крит → тренд не подтверждён")
print("-" * 50)

print("\n" + "=" * 70)
print("СГЛАЖИВАНИЕ МЕТОДОМ ПРОСТОЙ СКОЛЬЗЯЩЕЙ СРЕДНЕЙ (SMA3)")
print("=" * 70)

sma = np.full(n, np.nan)
for i in range(1, n - 1):
    sma[i] = (cases[i - 1] + cases[i] + cases[i + 1]) / 3

g = 3

delta_y_end = (cases[-1] - cases[-4]) / (g - 1)
sma[-1] = sma[-2] + delta_y_end

delta_y_start = (cases[3] - cases[0]) / (g - 1)
sma[0] = sma[1] - delta_y_start

print("\nРезультаты сглаживания SMA3 с восстановлением крайних точек:")
print("-" * 70)
print(f"{'Год':<8} {'Факт, чел.':<15} {'SMA3, чел.':<18} {'Отклонение':<15} {'Примечание':<15}")
print("-" * 70)

for i in range(n):
    dev = cases[i] - sma[i]
    note = "восстановленная" if i == 0 or i == n - 1 else "рассчитанная"
    print(f"{years[i]:<8} {cases[i]:<15,} {sma[i]:<18,.0f} {dev:<+15,.0f} {note:<15}")

print("-" * 70)

print("\n" + "=" * 70)
print("ЭКСПОНЕНЦИАЛЬНОЕ СГЛАЖИВАНИЕ (SES)")
print("=" * 70)

def exponential_smoothing(data, alpha):
    smoothed = np.zeros(len(data))
    smoothed[0] = data[0]
    for t in range(1, len(data)):
        smoothed[t] = alpha * data[t] + (1 - alpha) * smoothed[t - 1]
    return smoothed

alphas = [0.1, 0.3, 0.5, 0.7, 0.9]
ses_results = {}

print("\nРезультаты экспоненциального сглаживания с разными α:")
print("-" * 85)
print(f"{'α':<8} {'Характер сглаживания':<30} {'Описание':<45}")
print("-" * 85)
print(f"{0.1:<8} {'Сильное сглаживание':<30} {'Малая чувствительность к изменениям, гладкий ряд':<45}")
print(f"{0.3:<8} {'Умеренное сглаживание':<30} {'Рекомендуемое значение для экономических рядов':<45}")
print(f"{0.5:<8} {'Среднее сглаживание':<30} {'Равный вес предыдущим и текущим значениям':<45}")
print(f"{0.7:<8} {'Слабое сглаживание':<30} {'Высокая чувствительность к изменениям':<45}")
print(f"{0.9:<8} {'Очень слабое сглаживание':<30} {'Максимальная чувствительность, почти повторяет ряд':<45}")
print("-" * 85)

for alpha in alphas:
    ses_results[alpha] = exponential_smoothing(cases, alpha)

print("\nСглаженные значения SES для разных α:")
print("-" * 95)
print(f"{'Год':<8} {'Факт, чел.':<15}", end="")
for alpha in alphas:
    print(f" α={alpha:<7}", end="")
print()
print("-" * 95)

for i in range(n):
    print(f"{years[i]:<8} {cases[i]:<15,}", end="")
    for alpha in alphas:
        print(f" {ses_results[alpha][i]:<12,.0f}", end="")
    print()

print("-" * 95)

print("\n" + "=" * 70)
print("ВЫБОР ОПТИМАЛЬНОГО ПАРАМЕТРА α ПО МЕТРИКАМ")
print("=" * 70)

print(f"\n{'α':<8} {'MSE':<20} {'MAE':<20} {'RMSE':<20} {'MAPE (%)':<20}")
print("-" * 90)

best_alpha = None
best_mse = np.inf

for alpha in alphas:
    mse_val = mse(cases, ses_results[alpha])
    mae_val = mae(cases, ses_results[alpha])
    rmse_val = rmse(cases, ses_results[alpha])
    mape_val = mape(cases, ses_results[alpha])

    print(f"{alpha:<8} {mse_val:<20,.2f} {mae_val:<20,.2f} {rmse_val:<20,.2f} {mape_val:<20,.2f}%")

    if mse_val < best_mse:
        best_mse = mse_val
        best_alpha = alpha

print("-" * 90)
print(f"\nОптимальный параметр α = {best_alpha} (минимальная MSE = {best_mse:.2f})")

print("\n" + "=" * 70)
print("СРАВНЕНИЕ МЕТОДОВ СГЛАЖИВАНИЯ (SMA3 vs SES)")
print("=" * 70)

ses_opt = ses_results[best_alpha]

print(f"\n{'Метрика':<30} {'SMA3':<25} {f'SES (α={best_alpha})':<25}")
print("-" * 80)

mse_sma = mse(cases, sma)
mse_ses = mse(cases, ses_opt)
print(f"{'MSE (среднеквадратичная ошибка)':<30} {mse_sma:<25,.2f} {mse_ses:<25,.2f}")

mae_sma = mae(cases, sma)
mae_ses = mae(cases, ses_opt)
print(f"{'MAE (средняя абсолютная ошибка)':<30} {mae_sma:<25,.2f} {mae_ses:<25,.2f}")

rmse_sma = rmse(cases, sma)
rmse_ses = rmse(cases, ses_opt)
print(f"{'RMSE (корень из MSE)':<30} {rmse_sma:<25,.2f} {rmse_ses:<25,.2f}")

mape_sma = mape(cases, sma)
mape_ses = mape(cases, ses_opt)
print(f"{'MAPE (средняя % ошибка)':<30} {mape_sma:<25,.2f}% {mape_ses:<25,.2f}%")

print("-" * 80)

if mse_sma < mse_ses:
    print(f"\nВЫВОД: SMA3 показывает лучшие результаты (MSE = {mse_sma:.2f} < {mse_ses:.2f})")
    better_method = "SMA3"
else:
    print(f"\nВЫВОД: SES показывает лучшие результаты (MSE = {mse_ses:.2f} < {mse_sma:.2f})")
    better_method = f"SES (α={best_alpha})"

fig1, ax1 = plt.subplots(figsize=(14, 6))
ax1.plot(years, cases, 'o-', color='black', linewidth=1.5, markersize=4, label='Исходный ряд')
ax1.plot(years, sma, 's-', color='red', linewidth=2, markersize=5, label='SMA3 (с восстановлением)')
ax1.plot(years[0], sma[0], 'D', color='darkred', markersize=7, label='Восстановленные точки')
ax1.plot(years[-1], sma[-1], 'D', color='darkred', markersize=7)
ax1.set_title("Сглаживание методом простой скользящей средней SMA3", fontsize=14, fontweight='bold')
ax1.set_xlabel("Год", fontsize=12)
ax1.set_ylabel("Число случаев, чел.", fontsize=12)
ax1.grid(True, linestyle='--', alpha=0.6)
ax1.legend(loc='upper left', fontsize=10)

for i, (x, y) in enumerate(zip(years, sma)):
    if i % 4 == 0 or i == n - 1:
        ax1.annotate(f'{y / 1000:.0f}k', xy=(x, y), xytext=(0, 10),
                     textcoords="offset points", ha='center', fontsize=8)
plt.tight_layout()
plt.show()

fig2, ax2 = plt.subplots(figsize=(14, 6))
colors = ['blue', 'green', 'orange', 'purple', 'brown']
ax2.plot(years, cases, 'o-', color='black', linewidth=1.5, markersize=4, label='Исходный ряд')
for alpha, color in zip(alphas, colors):
    ax2.plot(years, ses_results[alpha], '-', color=color, linewidth=1.8, label=f'SES, α={alpha}')
ax2.set_title("Экспоненциальное сглаживание (SES) с разными параметрами α", fontsize=14, fontweight='bold')
ax2.set_xlabel("Год", fontsize=12)
ax2.set_ylabel("Число случаев, чел.", fontsize=12)
ax2.grid(True, linestyle='--', alpha=0.6)
ax2.legend(loc='upper left', fontsize=10)
plt.tight_layout()
plt.show()

fig3, ax3 = plt.subplots(figsize=(14, 6))
ax3.plot(years, cases, 'o-', color='black', linewidth=1.5, markersize=4, label='Исходный ряд')
ax3.plot(years, sma, 's-', color='red', linewidth=2, markersize=5, label='SMA3 (восстановленный)')
ax3.plot(years, ses_opt, '^-', color='blue', linewidth=2, markersize=5, label=f'SES (α={best_alpha})')
ax3.set_title(f"Сравнение методов сглаживания: SMA3 vs SES (α={best_alpha})", fontsize=14, fontweight='bold')
ax3.set_xlabel("Год", fontsize=12)
ax3.set_ylabel("Число случаев, чел.", fontsize=12)
ax3.grid(True, linestyle='--', alpha=0.6)
ax3.legend(loc='upper left', fontsize=10)

for i, (x, y) in enumerate(zip(years, sma)):
    if i % 4 == 0 or i == n - 1:
        ax3.annotate(f'{y / 1000:.0f}', xy=(x, y), xytext=(0, 10),
                     textcoords="offset points", ha='center', fontsize=7)
plt.tight_layout()
plt.show()