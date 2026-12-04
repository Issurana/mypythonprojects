import pandas as pd
from pathlib import Path

DATA = Path("data")

def find(pattern):
    return sorted(DATA.glob(pattern))[-1]

est = pd.read_csv(find("TB_burden_estimates_countries*.csv"))
notif = pd.read_csv(find("TB_notifications*.csv"), low_memory=False)
rr = pd.read_csv(find("RR_TB_burden_estimates*.csv"))

kz_est = est.loc[
    est["iso3"] == "KAZ",
    [
        "year",
        "e_inc_100k",
        "e_inc_100k_lo",
        "e_inc_100k_hi",
        "c_cdr",
        "e_mort_100k",
        "e_pop_num",
    ],
]
kz_notif = notif.loc[notif["iso3"] == "KAZ", ["year", "c_newinc"]]
kz_rr = rr.loc[rr["iso3"] == "KAZ", ["year", "e_rr_pct_new"]]

df = kz_est.merge(kz_notif, on="year", how="left")
df = df.merge(kz_rr, on="year", how="left")



df["notif_100k"] = (df["c_newinc"] / df["e_pop_num"] * 100000).round(1)

def world_bank(pattern, name):
    wb = pd.read_csv(find(pattern), skiprows=4)  # первые 4 строки служебные
    row = wb.loc[wb["Country Code"] == "KAZ"].iloc[0]  # строка Казахстана
    years = [c for c in wb.columns if c.isdigit()]  # столбцы-годы
    return pd.DataFrame(
        {"year": [int(y) for y in years], name: [row[y] for y in years]}
    )


df = df.merge(
    world_bank("API_NY.GDP.PCAP.CD*.csv", "gdp_pc_usd"), on="year", how="left"
)
df = df.merge(
    world_bank("API_SL.UEM.TOTL.ZS*.csv", "unemployment_pct"), on="year", how="left"
)

df = df[df["year"] >= 2000].sort_values("year")
df.to_csv("tb_kz.csv", index=False, encoding="utf-8-sig")

print(df.tail(10))
print("Готово! Строк:", len(df))
