import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_excel('Nigeria.xlsx', sheet_name='Sheet1')

df = df.sort_values('Year', ascending=True)

df_filtered = df[(df['Year'] >= 2000) & (df['Year'] <= 2024)]

years = df_filtered['Year'].values
cases = df_filtered['Amount'].values

print("=" * 70)
print("Данные за 2000–2024 гг.")
print("=" * 70)
for y, v in zip(years, cases):
    print(f"  {y}: {v:,}")
print()

n = len(cases)
trend = np.full(n, np.nan)

for i in range(1, n - 1):
    trend[i] = (cases[i - 1] + cases[i] + cases[i + 1]) / 3

cyclic = cases - trend

print("=" * 70)
print("Таблица расчёта циклической составляющей")
print("=" * 70)
print(f"{'Год':<8} {'Факт, y_t':<15} {'Тренд (SMA3)':<18} {'Отклонение C_t':<18} {'Характер':<12}")
print("-" * 75)

for i in range(n):
    year = years[i]
    fact = cases[i]
    tr = trend[i]
    dev = cyclic[i]

    if np.isnan(tr):
        print(f"{year:<8} {fact:<15,} {'-':<18} {'-':<18} {'-':<12}")
    else:
        if dev > 0:
            character = "выше тренда"
        elif dev < 0:
            character = "ниже тренда"
        else:
            character = "на тренде"
        print(f"{year:<8} {fact:<15,} {tr:<18,.0f} {dev:<+18,.0f} {character:<12}")

print("-" * 75)
print("Примечание: для 2000 и 2024 тренд не рассчитывается (крайние точки)")
print()

cyclic_clean = cyclic[~np.isnan(cyclic)]
positive = cyclic_clean[cyclic_clean > 0]
negative = cyclic_clean[cyclic_clean < 0]

print("=" * 70)
print("Статистика циклической составляющей")
print("=" * 70)
print(f"  Положительных отклонений (выше тренда): {len(positive)}")
print(f"  Отрицательных отклонений (ниже тренда): {len(negative)}")
print(f"  Максимальное превышение: {positive.max():+,.0f}")
print(f"  Максимальное снижение: {negative.min():+,.0f}")

years_plot = years[1:-1]
cyclic_plot = cyclic[1:-1]

colors = ['red' if val < 0 else 'green' for val in cyclic_plot]

fig, ax = plt.subplots(figsize=(14, 7))

bars = ax.bar(years_plot, cyclic_plot, color=colors, alpha=0.8, edgecolor='black', linewidth=1.2)

ax.axhline(y=0, color='black', linestyle='-', linewidth=1.5)

for bar, val in zip(bars, cyclic_plot):
    height = bar.get_height()
    if val > 0:
        ax.annotate(f'+{int(val):,}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 8),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=8, fontweight='bold')
    elif val < 0:
        ax.annotate(f'{int(val):,}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, -20),
                    textcoords="offset points",
                    ha='center', va='top', fontsize=8, fontweight='bold')

ax.set_title(
    "Циклическая составляющая временного ряда\nзаболеваемости туберкулёзом в Нигерии (2000–2024 гг.)\n(отклонение от тренда, скользящая средняя 3 года)",
    fontsize=14, fontweight='bold')
ax.set_xlabel("Год", fontsize=12)
ax.set_ylabel("Отклонение от тренда (число случаев)", fontsize=12)
ax.grid(True, linestyle='--', alpha=0.5, axis='y')

y_min = min(cyclic_plot)
y_max = max(cyclic_plot)
ax.set_ylim(y_min - abs(y_min) * 0.25, y_max + abs(y_max) * 0.1)

plt.xticks(years_plot, rotation=45)

from matplotlib.patches import Patch

legend_elements = [Patch(facecolor='green', alpha=0.8, label='Выше тренда'),
                   Patch(facecolor='red', alpha=0.8, label='Ниже тренда')]
ax.legend(handles=legend_elements, loc='upper left', fontsize=10)

plt.tight_layout()
plt.show()
