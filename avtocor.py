import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.stattools import durbin_watson

df = pd.read_excel('Nigeria.xlsx', sheet_name='Sheet1')

df = df.sort_values('Year', ascending=True)

df_filtered = df[(df['Year'] >= 2000) & (df['Year'] <= 2024)]

years = df_filtered['Year'].values
cases = df_filtered['Amount'].values

print("Данные за 2000–2024 гг.:")
for y, v in zip(years, cases):
    print(f"  {y}: {v:,}")

n = len(cases)
max_lag = min(12, n // 2)

print(f"\nКоличество наблюдений: n = {n}")
print(f"Максимальный лаг: {max_lag}")

print("\n" + "=" * 60)
print("Таблица оценок серийных автокорреляций")
print("=" * 60)
print(f"{'Лаг k':<8} {'Автокорреляция r_k':<20}")
print("-" * 30)

for k in range(1, max_lag + 1):
    y_t = cases[:-k]
    y_tk = cases[k:]
    y_mean = np.mean(cases)

    numerator = np.sum((y_t - y_mean) * (y_tk - y_mean))
    denominator = np.sum((cases - y_mean) ** 2)
    r_k = numerator / denominator

    print(f"{k:<8} {r_k:<20.4f}")

dw_stat = durbin_watson(cases)

print("\n" + "=" * 60)
print("Критерий Дарбина–Уотсона")
print("=" * 60)
print(f"Статистика Дарбина–Уотсона (d) = {dw_stat:.4f}")
print()

print(f"  d = {dw_stat:.4f}")
if dw_stat < 1.0:
    print("  → d < 1 → сильная положительная автокорреляция")
    print("  → Ряд НЕ является случайным, присутствует тренд")
elif dw_stat < 2.0:
    print("  → d < 2 → положительная автокорреляция")
elif dw_stat == 2.0:
    print("  → d = 2 → автокорреляция отсутствует")
elif dw_stat < 3.0:
    print("  → d < 3 → отрицательная автокорреляция")
else:
    print("  → d > 3 → сильная отрицательная автокорреляция")

fig, ax = plt.subplots(figsize=(12, 6))
plot_acf(cases, lags=max_lag, alpha=0.05, ax=ax)

ax.set_ylim(-0.3, 1.1)

ax.set_title("Коррелограмма (ACF) – Нигерия, заболеваемость туберкулёзом (2000–2024 гг.)",
             fontsize=14, fontweight='bold')
ax.set_xlabel("Лаг (годы)", fontsize=12)
ax.set_ylabel("Автокорреляция", fontsize=12)
ax.grid(True, linestyle='--', alpha=0.7)

for bar in ax.patches:
    height = bar.get_height()
    if abs(height) > 0.01:
        ax.annotate(f'{height:.3f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 5),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.show()