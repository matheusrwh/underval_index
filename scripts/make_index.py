# -------------------------------------------
# Estimativa do índice de desvalorização cambial
# seguindo o procedimento de Rodrik (2008).
#
# Autor: Matheus Rosa
# Data: 29-04-2026
# Fonte: PWT 11.0
# -------------------------------------------

import polars as pl
import statsmodels.api as sm
from linearmodels import PanelOLS
from pathlib import Path

# ---------- Configurando pastas
project_root = Path(__file__).resolve().parents[1]
data_raw = project_root / 'data/raw'
data_interim = project_root / 'data/interim'
data_processed = project_root / 'data/processed'

# ---------- Carregando dados brutos
pwt_raw = pl.read_excel(data_raw / 'pwt110.xlsx', sheet_name="Data")

# ---------- Tratando os dados
pwt_raw = pwt_raw.drop_nulls(subset=["pl_gdpo", "pop", "rgdpe", "xr"])

pwt_raw = pwt_raw.filter(
    (pl.col("pl_gdpo") > 0) &
    (pl.col("pop") > 0) &
    (pl.col("rgdpe") > 0) &
    (pl.col("xr") > 0)
)

# ---------- Organizando variáveis básicas
pwt_raw = pwt_raw.with_columns(
    (pl.col("pl_gdpo") * pl.col("xr")).alias("ppp"),
    (pl.col("xr") / (pl.col("pl_gdpo") * pl.col("xr"))).alias("rer"),
    (pl.col("xr") / (pl.col("pl_gdpo") * pl.col("xr"))).log().alias("ln_rer"),
    (pl.col("rgdpe") / pl.col("pop")).alias("gdppc"),
    (pl.col("rgdpe") / pl.col("pop")).log().alias("ln_gdppc"),
)

pwt_raw = pwt_raw.with_columns(
    ((pl.col("ln_gdppc")) - (pl.col("ln_gdppc").shift(1).over("countrycode"))).alias("gdppc_growth")
)

pwt = pwt_raw.select(["countrycode", "country", "year", "ln_rer", "ln_gdppc",
                      "gdppc_growth", "csh_i", "csh_g", "csh_x", "csh_m"])

pwt = pwt.rename({'countrycode': 'country_code'})

pwt.head()

# ---------- Correção do efeito Balassa-Samuelson
pwt_pandas = pwt.to_pandas().set_index(["country_code", "year"])

y = pwt_pandas["ln_rer"]
X = pwt_pandas["ln_gdppc"]

X = sm.add_constant(X)

model = PanelOLS(y, X, entity_effects=False, time_effects=True)
res = model.fit(cov_type='clustered', cluster_entity=True)

# \beta = -0,240 em Rodrik (2008) com PWT 6.2
print(res.summary)

predict = res.predict(X)

pwt_pandas['ln_rer_hat'] = predict

pwt = pl.from_pandas(pwt_pandas.reset_index())

# ---------- Índice de desvalorização cambial
pwt = pwt.with_columns(
    (pl.col("ln_rer") - pl.col("ln_rer_hat")).alias("ln_underval")
)

# ---------- Salvando dados intermediários
pwt.write_csv(data_interim / 'underval_index.csv')

# ---------- Salvando dados para modelagem
pwt_model = pwt.select(["country_code", "year", "ln_underval", "csh_i", "csh_g", "csh_x", "csh_m"])
pwt_model.write_csv(data_processed / 'underval_index_model.csv')