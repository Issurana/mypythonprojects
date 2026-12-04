import warnings
warnings.filterwarnings("ignore")

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

sys.stdout.reconfigure(encoding="utf-8")  
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
os.makedirs("результаты", exist_ok=True)

df = pd.read_csv("tb_kz.csv")
reg = pd.read_csv("tb_kz_regions.csv")

df.info()
print(df.describe().T)
print("Пропуски:")
print(df.isna().sum())

for col in df.columns[1:]:
    s = df[col]
    single = s.isna() & s.shift(1).notna() & s.shift(-1).notna()
    if single.any():
        df.loc[single, col] = s.interpolate()[single]
        print("Заполнено:", col, list(df["year"][single]))
print("Проверка одиночных пропусков завершена")

for col in ["e_inc_100k", "notif_100k", "bns_inc_100k"]:
    change = df[col].pct_change(fill_method=None) * 100
    for i in range(len(df)):
        if abs(change[i]) > 20:
            print("Скачок:", col, df["year"][i], round(change[i], 1), "%")



plt.figure(figsize=(10, 5))
plt.fill_between(
    df["year"],
    df["e_inc_100k_lo"],
    df["e_inc_100k_hi"],
    alpha=0.2,
    label="Интервал оценки ВОЗ",
)
plt.plot(df["year"], df["e_inc_100k"], "o-", label="Оценка ВОЗ")
plt.plot(df["year"], df["notif_100k"], "s--", label="Зарегистрированная")
plt.axvspan(2019.5, 2021.5, color="grey", alpha=0.3, label="COVID-19")
plt.title("Заболеваемость туберкулёзом в Казахстане")
plt.xlabel("Год")
plt.ylabel("Случаев на 100 тыс.")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("результаты/график1.png", dpi=150)
plt.close()


data = df.set_index("year")
last = data.index.max()


def cagr(col, start, end):
    return ((data[col][end] / data[col][start]) ** (1 / (end - start)) - 1) * 100


rows = []
for start, end in [(2000, 2010), (2010, 2019), (2019, last)]:
    rows.append(
        {
            "Период": f"{start}-{end}",
            "Оценка ВОЗ, %": round(cagr("e_inc_100k", start, end), 1),
            "Зарегистрированная, %": round(cagr("notif_100k", start, end), 1),
        }
    )
table1 = pd.DataFrame(rows)
print("\nТаблица 1. Среднегодовой темп изменения заболеваемости (CAGR)")
print(table1.to_string(index=False))
table1.to_csv("результаты/таблица1_CAGR.csv", index=False, encoding="utf-8-sig")


year = reg["year"].max()
r = reg[reg["year"] == year].sort_values("incidence_100k")
rk = data["bns_inc_100k"][year]

plt.figure(figsize=(9, 7))
plt.barh(r["region"], r["incidence_100k"])
plt.axvline(rk, color="black", linestyle="--", label="РК = " + str(rk))
plt.title("Заболеваемость по регионам, " + str(year))
plt.xlabel("Случаев на 100 тыс.")
plt.legend()
plt.tight_layout()
plt.savefig("результаты/график2.png", dpi=150)
plt.close()

print("\nТоп-3 региона:")
print(r.tail(3)[::-1])


names = {"gdp_pc_usd": "ВВП на душу, $", "unemployment_pct": "Безработица, %"}
rows = []
for col in names:
    rho, p = spearmanr(df["e_inc_100k"], df[col])
    rho2, p2 = spearmanr(df["e_inc_100k"].diff()[1:], df[col].diff()[1:])
    rows.append(
        {
            "Показатель": names[col],
            "rho (уровни)": round(rho, 2),
            "p (уровни)": round(p, 4),
            "rho (разности)": round(rho2, 2),
            "p (разности)": round(p2, 4),
            "Значимо (разности)": "да" if p2 < 0.05 else "нет",
        }
    )
table2 = pd.DataFrame(rows)
print("\nТаблица 2. Корреляция Спирмена с заболеваемостью (оценка ВОЗ)")
print(table2.to_string(index=False))
table2.to_csv("результаты/таблица2_корреляции.csv", index=False, encoding="utf-8-sig")


y = data["e_inc_100k"]
series = {"исходный": y, "логарифм": np.log(y), "разности": y.diff().dropna()}

rows = []
for name in series:
    s = series[name]
    p_adf = adfuller(s, maxlag=2)[1]
    p_kpss = kpss(s, regression="c", nlags="auto")[1]
    if p_adf < 0.05 and p_kpss > 0.05:
        result = "стационарен"
    elif p_adf >= 0.05 and p_kpss <= 0.05:
        result = "нестационарен"
    else:
        result = "тесты не согласуются"
    rows.append(
        {
            "Ряд": name,
            "ADF p": round(p_adf, 3),
            "KPSS p": round(p_kpss, 3),
            "Вывод": result,
        }
    )
table3 = pd.DataFrame(rows)
print("\nТаблица 3. Тесты стационарности (ADF и KPSS)")
print(table3.to_string(index=False))
table3.to_csv(
    "результаты/таблица3_стационарность.csv", index=False, encoding="utf-8-sig"
)


dy = y.diff().dropna()

plot_acf(dy, lags=8)
plt.title("ACF первых разностей")
plt.savefig("результаты/график3_ACF.png", dpi=150)
plt.close()

plot_pacf(dy, lags=8, method="ywm")
plt.title("PACF первых разностей")
plt.savefig("результаты/график4_PACF.png", dpi=150)
plt.close()

print("\nГрафики и таблицы сохранены в папку результаты")
