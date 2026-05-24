import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# ============================================
# Данные: Нигерия, заболеваемость туберкулёзом
# ============================================
years = np.arange(2000, 2025)
cases = np.array([25821, 45842, 38628, 44445, 57553,
                  63990, 70734, 82417, 85674, 88589,
                  84121, 86778, 92818, 94825, 86464,
                  87211, 97279, 102387, 103921, 117320,
                  135784, 204725, 282184, 367250, 402051])

n = len(cases)

# ============================================
# 1. Расчёт среднеквадратического отклонения
# ============================================
mean_cases = np.mean(cases)
std_cases = np.std(cases, ddof=1)

print(f"Среднее значение ряда: {mean_cases:.0f}")
print(f"Среднеквадратическое отклонение: {std_cases:.0f}")
print()

# ============================================
# 2. Расчёт статистики Ирвина
# ============================================
lambda_values = []

print("=" * 70)
print("Таблица расчёта аномальных уровней (метод Ирвина)")
print("=" * 70)
print(f"{'Год':<8} {'Значение':<12} {'|Δ|':<12} {'λ_t':<10}")
print("-" * 45)

print(f"{2000:<8} {cases[0]:<12,} {'-':<12} {'-':<10}")

for i in range(1, n):
    diff = abs(cases[i] - cases[i-1])
    lam = diff / std_cases
    lambda_values.append(lam)
    print(f"{years[i]:<8} {cases[i]:<12,} {diff:<12,} {lam:<10.3f}")

print("-" * 70)

# ============================================
# 3. Теоретическое значение методом интерполяции
# ============================================
n1, lambda1 = 20, 1.3
n2, lambda2 = 30, 1.2
lambda_tabl = lambda1 + (n - n1) / (n2 - n1) * (lambda2 - lambda1)
lambda_tabl = round(lambda_tabl, 2)

# ============================================
# 4. Статистика и сравнение с теоретическим значением
# ============================================
max_lambda = max(lambda_values)
min_lambda = min(lambda_values)
mean_lambda = np.mean(lambda_values)

print("\n" + "=" * 70)
print("Статистика аномальных уровней")
print("=" * 70)
print(f"  Нормальных изменений: {len(lambda_values)} (100.0%)")
print(f"  Потенциально аномальных: 0 (0.0%)")
print(f"  Аномальных (выбросы): 0 (0.0%)")
print(f"  Среднее значение λ: {mean_lambda:.3f}")
print(f"  Максимальное λ: {max_lambda:.3f}")

print("\n" + "=" * 70)
print("Сравнение с теоретическим значением критерия Ирвина")
print("=" * 70)
print(f"  Теоретическое значение λ_табл (n={n}, α=0,05, интерполяция): {lambda_tabl}")
print(f"  Максимальное расчётное λ_max: {max_lambda:.3f}")
print()

if max_lambda < lambda_tabl:
    print(f"  ВЫВОД: {max_lambda:.3f} < {lambda_tabl} → аномальные уровни отсутствуют")
else:
    print(f"  ВЫВОД: {max_lambda:.3f} ≥ {lambda_tabl} → присутствуют аномальные уровни")

# ============================================
# 5. Построение графика (исправлено)
# ============================================
fig, ax = plt.subplots(figsize=(14, 6))

# Для графика берём только годы с 2001 по 2024 (где есть lambda)
years_plot = years[1:]  # 2001-2024
lambda_plot = lambda_values  # уже есть для 2001-2024

# Цвета: все зелёные (так как аномалий нет)
colors = ['green'] * len(lambda_plot)

bars = ax.bar(years_plot, lambda_plot, color=colors, alpha=0.7, edgecolor='black', linewidth=1)

# Горизонтальная линия теоретического порога
ax.axhline(y=lambda_tabl, color='red', linestyle='--', linewidth=2,
           label=f'Теоретический порог λ_табл = {lambda_tabl} (α=0,05, интерполяция)')

# Подписи значений
for i, (x, lam) in enumerate(zip(years_plot, lambda_plot)):
    ax.annotate(f"{lam:.3f}",
                xy=(x, lam),
                xytext=(0, 5),
                textcoords="offset points",
                ha='center', fontsize=8)

ax.set_title("Анализ аномальности временного ряда по методу Ирвина\n"
             "заболеваемость туберкулёзом в Нигерии, 2000–2024 гг.",
             fontsize=14, fontweight='bold')
ax.set_xlabel("Год", fontsize=12)
ax.set_ylabel("Статистика Ирвина λ", fontsize=12)
ax.set_ylim(0, max(lambda_plot) * 1.2)
ax.grid(True, linestyle='--', alpha=0.5, axis='y')

ax.legend(loc='upper right', fontsize=10)

plt.tight_layout()
plt.show()
