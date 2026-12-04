import pandas as pd

t = pd.read_excel("data/3.3.2 рус.xlsx", sheet_name="3.3.2", header=None)
t = t.iloc[:, [0] + list(range(2, 18))]  
t.columns = ["name"] + list(range(2010, 2026)) 
t["name"] = t["name"].str.strip() 

kz = t.iloc[3].drop("name")  
men = t.iloc[8:28].set_index("name")  
women = t.iloc[30:50].set_index("name")  

reg = ((men + women) / 2).loc[:, 2020:]


regions = reg.stack().reset_index().dropna()
regions.columns = ["region", "year", "incidence_100k"]
regions["incidence_100k"] = regions["incidence_100k"].astype(float).round(1)
regions.to_csv("tb_kz_regions.csv", index=False, encoding="utf-8-sig")

df = pd.read_csv("tb_kz.csv")
df["bns_inc_100k"] = df["year"].map(kz)
df.to_csv("tb_kz.csv", index=False, encoding="utf-8-sig")

print(regions[regions["year"] == 2025].sort_values("incidence_100k", ascending=False))
