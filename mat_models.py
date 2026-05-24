import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm

years = np.arange(2000, 2025)
cases = np.array([25821, 45842, 38628, 44445, 57553, 63990, 70734, 82417,
                  85674, 88589, 84121, 86778, 92818, 94825, 86464, 87211,
                  97279, 102387, 103921, 117320, 135784, 204725, 282184,
                  367250, 402051])

n = len(cases)
t = np.arange(1, n + 1)

linear_coef = np.polyfit(t, cases, 1)
linear_pred = np.polyval(linear_coef, t)
linear_r2 = 1 - np.sum((cases - linear_pred)**2) / np.sum((cases - np.mean(cases))**2)

quad_coef = np.polyfit(t, cases, 2)
quad_pred = np.polyval(quad_coef, t)
quad_r2 = 1 - np.sum((cases - quad_pred)**2) / np.sum((cases - np.mean(cases))**2)

cubic_coef = np.polyfit(t, cases, 3)
cubic_pred = np.polyval(cubic_coef, t)
cubic_r2 = 1 - np.sum((cases - cubic_pred)**2) / np.sum((cases - np.mean(cases))**2)

log_cases = np.log(cases)
exp_coef = np.polyfit(t, log_cases, 1)
exp_pred = np.exp(exp_coef[1]) * np.exp(exp_coef[0] * t)
exp_r2 = 1 - np.sum((cases - exp_pred)**2) / np.sum((cases - np.mean(cases))**2)

print("R² линейная: {:.4f}".format(linear_r2))
print("R² квадратичная: {:.4f}".format(quad_r2))
print("R² кубическая: {:.4f}".format(cubic_r2))
print("R² экспоненциальная: {:.4f}".format(exp_r2))

best_r2 = max([linear_r2, quad_r2, cubic_r2, exp_r2])
if best_r2 == linear_r2:
    best_model = "Линейная"
    best_coef = linear_coef
elif best_r2 == quad_r2:
    best_model = "Квадратичная"
    best_coef = quad_coef
elif best_r2 == cubic_r2:
    best_model = "Кубическая"
    best_coef = cubic_coef
else:
    best_model = "Экспоненциальная"
    best_coef = exp_coef

print("\nЛучшая модель: {}".format(best_model))
print("Лучший R²: {:.4f}".format(best_r2))

if best_model == 'Линейная':
    print("\nУравнение: y = {:.2f}·t + {:.0f}".format(best_coef[0], best_coef[1]))
elif best_model == 'Квадратичная':
    print("\nУравнение: y = {:.4f}·t² + {:.4f}·t + {:.0f}".format(best_coef[0], best_coef[1], best_coef[2]))
elif best_model == 'Кубическая':
    print("\nУравнение: y = {:.4f}·t³ + {:.4f}·t² + {:.4f}·t + {:.0f}".format(best_coef[0], best_coef[1], best_coef[2], best_coef[3]))
else:
    print("\nУравнение: y = {:.0f}·e^({:.4f}·t)".format(np.exp(exp_coef[1]), exp_coef[0]))

if best_model == 'Линейная':
    X = sm.add_constant(t)
    model = sm.OLS(cases, X).fit()
elif best_model == 'Квадратичная':
    X = np.column_stack([t**2, t, np.ones(n)])
    model = sm.OLS(cases, X).fit()
elif best_model == 'Кубическая':
    X = np.column_stack([t**3, t**2, t, np.ones(n)])
    model = sm.OLS(cases, X).fit()
else:
    X = sm.add_constant(t)
    model = sm.OLS(log_cases, X).fit()

print("\nR² = {:.4f}".format(model.rsquared))
print("F = {:.2f}".format(model.fvalue))
print("p-value = {:.2e}".format(model.f_pvalue))

if best_model == 'Кубическая':
    print("\nКоэффициенты:")
    print("t³: {:.4f} (p={:.2e})".format(model.params[0], model.pvalues[0]))
    print("t²: {:.4f} (p={:.2e})".format(model.params[1], model.pvalues[1]))
    print("t: {:.4f} (p={:.2e})".format(model.params[2], model.pvalues[2]))
    print("const: {:.0f} (p={:.2e})".format(model.params[3], model.pvalues[3]))

fig, ax = plt.subplots(figsize=(14, 7))

ax.plot(years, cases, 'o-', color='black', linewidth=1.5, markersize=5, label='Исходные данные')
ax.plot(years, linear_pred, 'b--', alpha=0.7, label=f'Линейная (R²={linear_r2:.3f})')
ax.plot(years, quad_pred, 'g-.', alpha=0.7, label=f'Квадратичная (R²={quad_r2:.3f})')
ax.plot(years, cubic_pred, 'r-', linewidth=2, label=f'Кубическая (R²={cubic_r2:.3f})')
ax.plot(years, exp_pred, 'm:', alpha=0.7, label=f'Экспоненциальная (R²={exp_r2:.3f})')

ax.set_xlabel('Год', fontsize=12)
ax.set_ylabel('Число случаев, чел.', fontsize=12)
ax.set_title('Сравнение моделей тренда\nзаболеваемость туберкулёзом в Нигерии, 2000–2024 гг.',
             fontsize=14, fontweight='bold')
ax.legend(loc='upper left', fontsize=10)
ax.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.show()