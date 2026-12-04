import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.exponential_smoothing.ets import ETSModel

df = pd.read_csv("tb_kz.csv")
y = df.set_index("year")["e_inc_100k"]
years = np.arange(2026, 2031)
h = len(years)


base = y[2015]
goal_2025 = round(base * 0.5, 1)
goal_2030 = round(base * 0.2, 1)
print(
    "2015:",
    base,
    " цель 2025:",
    goal_2025,
    " факт 2025:",
    y[2025],
    " цель 2030:",
    goal_2030,
)


m1 = ARIMA(y.values, order=(0, 1, 0), trend="t").fit()
f1 = m1.get_forecast(h)
drift = f1.predicted_mean
drift_ci = f1.conf_int(alpha=0.05)

m2 = ETSModel(pd.Series(y.values), error="add", trend="add", damped_trend=True).fit(
    disp=False
)
f2 = m2.get_prediction(start=len(y), end=len(y) + h - 1).summary_frame(alpha=0.05)
holt = f2["mean"].values
holt_ci = f2[["pi_lower", "pi_upper"]].values

table = pd.DataFrame(
    {
        "Год": years,
        "Дрейф": drift.round(1),
        "Дрейф от": drift_ci[:, 0].round(1),
        "Дрейф до": drift_ci[:, 1].round(1),
        "Холт": holt.round(1),
        "Холт от": holt_ci[:, 0].round(1),
        "Холт до": holt_ci[:, 1].round(1),
    }
)
print(table.to_string(index=False))
table.to_csv("результаты/таблица5_прогноз.csv", index=False, encoding="utf-8-sig")


plt.figure(figsize=(10, 5))
plt.plot(y.index, y, "ko-", label="Факт")
plt.plot(years, drift, "o--", label="Дрейф")
plt.fill_between(years, drift_ci[:, 0], drift_ci[:, 1], alpha=0.15)
plt.plot(years, holt, "s--", label="Холт")
plt.fill_between(years, holt_ci[:, 0], holt_ci[:, 1], alpha=0.15)
plt.axhline(
    goal_2030, color="red", linestyle=":", label="Цель ВОЗ 2030 = " + str(goal_2030)
)
plt.title("Прогноз заболеваемости туберкулёзом до 2030 года")
plt.xlabel("Год")
plt.ylabel("Случаев на 100 тыс.")
plt.ylim(bottom=0)
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("результаты/график6_прогноз.png", dpi=150)
plt.close()
