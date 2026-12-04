import warnings

warnings.filterwarnings("ignore")

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.stats.diagnostic import acorr_ljungbox

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
os.makedirs("результаты", exist_ok=True)

df = pd.read_csv("tb_kz.csv")
y = df.set_index("year")["e_inc_100k"]
y.index = y.index.astype(int)


covid = pd.Series(0, index=y.index)
covid[[2020, 2021]] = 1


train, test = y[:-4], y[-4:]
h = len(test)
print(
    "Обучение:",
    train.index[0],
    "-",
    train.index[-1],
    "  Тест:",
    test.index[0],
    "-",
    test.index[-1],
)


def naive(tr, h):
    return np.repeat(tr.iloc[-1], h)  


def drift(tr, h):
    slope = (tr.iloc[-1] - tr.iloc[0]) / (
        len(tr) - 1
    )  
    return tr.iloc[-1] + slope * np.arange(1, h + 1)


def exp_trend(tr, h):
    b, a = np.polyfit(tr.index, np.log(tr), 1)  
    future = np.arange(tr.index[-1] + 1, tr.index[-1] + h + 1)
    return np.exp(a + b * future)


def holt(tr, h):
    m = ExponentialSmoothing(tr.values, trend="add", damped_trend=True).fit()
    return m.forecast(h)



rows = []
for p in range(3):
    for q in range(3):
        try:
            m = ARIMA(train.values, order=(p, 1, q), trend="t").fit()
            rows.append([p, q, round(m.aic, 2)])
        except Exception:
            pass
aic_table = pd.DataFrame(rows, columns=["p", "q", "AIC"]).sort_values("AIC")
print("\nПеребор ARIMA(p,1,q):")
print(aic_table.to_string(index=False))
p, q = int(aic_table.iloc[0]["p"]), int(aic_table.iloc[0]["q"])
order = (p, 1, q)
print("Лучшая по AIC: ARIMA", order)


def arima(tr, h):
    m = ARIMA(tr.values, order=order, trend="t").fit()
    return m.forecast(h)


def arima_covid(tr, h):
    x = covid[tr.index]
    if x.sum() == 0: 
        return arima(tr, h)
    m = ARIMA(tr.values, exog=x.values, order=order, trend="t").fit()
    return m.forecast(h, exog=np.zeros(h))  # в будущем covid = 0



m = ARIMA(train.values, order=order, trend="t").fit()
lb = acorr_ljungbox(m.resid[1:], lags=[5])
lb_p = lb["lb_pvalue"].iloc[0]
print(
    "\nЛьюнг-Бокс (лаг 5): p =",
    round(lb_p, 3),
    (
        "-> остатки похожи на белый шум"
        if lb_p > 0.05
        else "-> в остатках осталась автокорреляция"
    ),
)

m_cov = ARIMA(
    train.values, exog=covid[train.index].values, order=order, trend="t"
).fit()
print(
    "AIC без covid:",
    round(m.aic, 2),
    "  с covid:",
    round(m_cov.aic, 2),
    "  коэффициент covid:",
    round(m_cov.params[1], 2),
)


def metrics(fact, fc):
    e = np.array(fact) - np.array(fc)
    mae = np.mean(np.abs(e))
    rmse = np.sqrt(np.mean(e**2))
    mape = np.mean(np.abs(e / np.array(fact))) * 100
    return round(mae, 2), round(rmse, 2), round(mape, 1)


models = {
    "Наивная": naive,
    "Дрейф": drift,
    "Экспоненциальный тренд": exp_trend,
    "Холт с затуханием": holt,
    f"ARIMA{order}": arima,
    f"ARIMA{order} + COVID": arima_covid,
}

forecasts = {}
results = []
for name, f in models.items():
    fc = f(train, h)
    forecasts[name] = fc
    mae, rmse, mape = metrics(test, fc)

    facts, preds = [], []
    for i in range(15, len(y)):
        tr = y.iloc[:i]
        preds.append(f(tr, 1)[0])
        facts.append(y.iloc[i])
    rmse_cv = metrics(facts, preds)[1]

    results.append([name, mae, rmse, mape, rmse_cv])

table = pd.DataFrame(
    results, columns=["Модель", "MAE", "RMSE", "MAPE, %", "RMSE (окно)"]
)
table = table.sort_values("RMSE")
print("\nТаблица метрик (тест", test.index[0], "-", test.index[-1], "):")
print(table.to_string(index=False))
table.to_csv("результаты/таблица4_метрики.csv", index=False, encoding="utf-8-sig")


b, a = np.polyfit(train.index, np.log(train), 1)
print("\nЭкспоненциальный тренд: изменение", round((np.exp(b) - 1) * 100, 1), "% в год")
hm = ExponentialSmoothing(train.values, trend="add", damped_trend=True).fit()
print(
    "Холт: alpha =",
    round(hm.params["smoothing_level"], 3),
    " beta =",
    round(hm.params["smoothing_trend"], 3),
    " phi =",
    round(hm.params["damping_trend"], 3),
)

plt.figure(figsize=(10, 5))
plt.plot(y.loc[2010:].index, y.loc[2010:], "ko-", label="Факт", linewidth=2)
for name, fc in forecasts.items():
    plt.plot(test.index, fc, "--", marker=".", label=name)
plt.axvline(train.index[-1] + 0.5, color="grey", linestyle=":")
plt.title("Факт и прогнозы моделей на тестовых годах")
plt.xlabel("Год")
plt.ylabel("Случаев на 100 тыс.")
plt.legend(fontsize=8)
plt.grid(alpha=0.3)
plt.savefig("результаты/график5_модели.png", dpi=150)
plt.close()

print("\nГотово! Таблица и график 5 в папке результаты")
