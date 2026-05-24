import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_excel('Nigeria.xlsx', sheet_name='Sheet1')

df = df.sort_values('Year', ascending=True)


years_all = df['Year'].values
values_all = df['Amount'].values

print("Все данные (2000–2024 гг.):")
for y, v in zip(years_all, values_all):
    print(f"  {y}: {v:,}")


plt.figure(figsize=(15, 6))
bars = plt.bar(years_all, values_all, color='steelblue', edgecolor='black', linewidth=0.5)


plt.title('Динамика числа случаев туберкулёза в Нигерии (2000–2024 гг.)',
          fontsize=14, fontweight='bold')
plt.xlabel('Год', fontsize=12)
plt.ylabel('Число случаев, чел.', fontsize=12)

plt.grid(axis='y', linestyle='--', alpha=0.6)
plt.xticks(years_all[::2], rotation=45)
plt.tight_layout()
plt.show()

