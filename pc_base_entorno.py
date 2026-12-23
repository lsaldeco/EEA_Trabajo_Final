"""
Predicción conforme aplicada a la temperatura máxima de verano en Córdoba.
Versión 2: suma datos de puntos del entorno.

Objetivo: pronosticar la Tmax del día t+1 en Córdoba con datos del día t, durante
el verano (diciembre, enero y febrero), y convertir esa predicción en un
intervalo con cobertura garantizada del 90% usando split conformal.

Novedad de esta versión: además de Córdoba, se usan cinco puntos alrededor.
Los frentes fríos suelen llegar desde el sur y el suroeste, así que la
temperatura y la presión "aguas arriba" pueden anticipar lo que pasará mañana.

Datos: ERA5 a través de la API histórica de Open-Meteo.
Partición por temporadas completas (nunca al azar):
    entrenamiento 1991-2011 | calibración 2012-2018 | test 2019-2025
Cada temporada se nombra por el año en que termina: el verano 2013 va de
diciembre de 2012 a febrero de 2013.
"""

import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import statsmodels.api as sm
from sklearn.ensemble import RandomForestRegressor

ALPHA = 0.10  # 1 - ALPHA = 90% de cobertura nominal
archivo = "/home/laura/Especializacion/EEA/entorno_verano.csv"

# Puntos: nombre corto -> (latitud, longitud)
PUNTOS = {
    "cba": (-31.42, -64.18),    # Córdoba (el punto a predecir)
    "srosa": (-36.62, -64.29),  # Santa Rosa, La Pampa (sur)
    "nqn": (-38.95, -68.06),    # Neuquén (suroeste)
    "mza": (-32.89, -68.84),    # Mendoza (oeste)
    "sde": (-27.79, -64.26),    # Santiago del Estero (norte)
    "ros": (-32.95, -60.64),    # Rosario (este)
}
VARIABLES = ("temperature_2m_max,temperature_2m_min,pressure_msl_mean,"
             "wind_direction_10m_dominant,dew_point_2m_mean")
NOMBRES = {"temperature_2m_max": "tmax", "temperature_2m_min": "tmin",
           "pressure_msl_mean": "pres", "wind_direction_10m_dominant": "vdir",
           "dew_point_2m_mean": "rocio"}


# =============================================================================
# 1. DATOS
# =============================================================================
# Una descarga por punto, guardada en su propio CSV (solo la primera vez).
# Desde el 30/11/1990 (el "día anterior" del 1 de diciembre) al 28/02/2025.

def descargar(nombre, lat, lon, intentos=6):
    archivo = f"punto_{nombre}.csv"
    if not os.path.exists(archivo):
        params = {"latitude": lat, "longitude": lon,
                  "start_date": "1990-11-30", "end_date": "2025-02-28",
                  "daily": VARIABLES, "timezone": "America/Argentina/Cordoba"}
        for i in range(intentos):
            print(f"Descargando {nombre} (intento {i + 1})...")
            r = requests.get("https://archive-api.open-meteo.com/v1/archive",
                             params=params, timeout=120)
            if r.status_code == 429:                 # límite de uso: esperar y reintentar
                espera = 60 * (i + 1)
                print(f"  Límite de la API, espero {espera} s...")
                time.sleep(espera)
                continue
            r.raise_for_status()                     # cualquier otro error corta acá
            pd.DataFrame(r.json()["daily"]).to_csv(archivo, index=False)
            time.sleep(5)                            # pausa entre puntos
            break
        else:
            raise RuntimeError(f"No se pudo descargar {nombre}: probar más tarde")
    d = pd.read_csv(archivo, parse_dates=["time"]).rename(columns=NOMBRES)
    return d.rename(columns={c: f"{c}_{nombre}" for c in d.columns if c != "time"})


df = None
for nombre, (lat, lon) in PUNTOS.items():
    d = descargar(nombre, lat, lon)
    df = d if df is None else df.merge(d, on="time")

print(f"Días: {len(df)} | columnas: {df.shape[1]} | faltantes: {df.isna().sum().sum()}\n")


# =============================================================================
# 2. VARIABLES Y PARES t -> t+1
# =============================================================================

# --- Córdoba ---
# Viento como seno y coseno (la dirección es circular). coseno ~ 1 con viento norte.
rad = np.deg2rad(df["vdir_cba"])
df["viento_sin"] = np.sin(rad)
df["viento_cos"] = np.cos(rad)
# Cambio de presión respecto del día anterior: una caída anticipa frentes.
df["dpres_cba"] = df["pres_cba"].diff()

# --- Entorno ---
# Diferencia de presión entre cada punto y Córdoba (gradiente de presión):
# no necesita centrarse porque ya está cerca de cero.
otros = [p for p in PUNTOS if p != "cba"]
for p in otros:
    df[f"dpres_{p}_cba"] = df[f"pres_{p}"] - df["pres_cba"]

# Respuesta: la Tmax de Córdoba del día siguiente.
df["tmax_manana"] = df["tmax_cba"].shift(-1)
df["fecha_manana"] = df["time"].shift(-1)

# Solo pares cuyo "mañana" cae en diciembre, enero o febrero.
datos = df[df["fecha_manana"].dt.month.isin([12, 1, 2])].dropna().copy()

# Temporada: diciembre cuenta para el verano del año siguiente.
datos["temporada"] = datos["fecha_manana"].dt.year + (datos["fecha_manana"].dt.month == 12)

# Ciclo estacional dentro del verano (fecha de mañana, conocida de antemano).
ang = 2 * np.pi * datos["fecha_manana"].dt.dayofyear / 365.25
datos["estac_sin"] = np.sin(ang)
datos["estac_cos"] = np.cos(ang)

print(f"Pares t -> t+1 en verano: {len(datos)}\n")


# =============================================================================
# 3. PARTICIÓN POR TEMPORADAS
# =============================================================================

train = datos[datos["temporada"] <= 2011].copy()
cal = datos[(datos["temporada"] >= 2012) & (datos["temporada"] <= 2018)].copy()
test = datos[datos["temporada"] >= 2019].copy()
print(f"Tamaños -> entrenamiento: {len(train)} | calibración: {len(cal)} | test: {len(test)}\n")

# Presión de Córdoba centrada con la media de entrenamiento.
media_p = train["pres_cba"].mean()
for d in (train, cal, test):
    d["presion_anom"] = d["pres_cba"] - media_p

predictores_cba = ["tmax_cba", "tmin_cba", "presion_anom", "dpres_cba", "rocio_cba",
                   "viento_sin", "viento_cos", "estac_sin", "estac_cos"]
predictores_entorno = [f"tmax_{p}" for p in otros] + [f"dpres_{p}_cba" for p in otros]
predictores = predictores_cba + predictores_entorno

X_train, y_train = train[predictores], train["tmax_manana"]
X_cal, y_cal = cal[predictores], cal["tmax_manana"]
X_test, y_test = test[predictores], test["tmax_manana"]

# =============================================================================
# 4. MODELO DE BASE: REGRESIÓN LINEAL
# =============================================================================

modelo = sm.OLS(y_train, sm.add_constant(X_train)).fit()
print(modelo.summary(), "\n")


def predecir(X):
    """Predicción del modelo lineal (agrega la columna de unos del intercepto)."""
    return modelo.predict(sm.add_constant(X, has_constant="add")).values


pred_cal = predecir(X_cal)
pred_test = predecir(X_test)


# =============================================================================
# 5. SPLIT CONFORMAL
# =============================================================================

def split_conformal(y_cal, pred_cal, pred_test, alpha=0.10):
    """Intervalos de predicción por split conformal con residuo absoluto."""
    scores = np.abs(y_cal - pred_cal)            # paso 1: score de no conformidad
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))      # paso 2: posición corregida
    q_hat = np.sort(scores)[k - 1]               # paso 3: cuantil de los scores
    return pred_test - q_hat, pred_test + q_hat, q_hat, scores  # paso 4: intervalo


inf, sup, q_hat, scores = split_conformal(y_cal.values, pred_cal, pred_test, ALPHA)
cubre = (y_test.values >= inf) & (y_test.values <= sup)

n_cal = len(scores)
k = int(np.ceil((n_cal + 1) * (1 - ALPHA)))
print("=== Split conformal ===")
print(f"n calibración = {n_cal} | k = {k} | q_hat = {q_hat:.2f} °C")
print(f"Cobertura en test = {cubre.mean():.1%} (nominal {1 - ALPHA:.0%})")
print(f"Ancho del intervalo = {2 * q_hat:.1f} °C\n")

# Referencia "sin modelo": intervalo del 90% central de la Tmax de entrenamiento.
lim_sin_modelo = np.quantile(y_train, [ALPHA / 2, 1 - ALPHA / 2])
print(f"Referencia sin modelo: ancho = {lim_sin_modelo[1] - lim_sin_modelo[0]:.1f} °C\n")


# Comparaciones: persistencia, modelo solo con Córdoba y random forest.
err_pers = np.abs(y_test.values - test["tmax_cba"].values)
print(f"Error medio -> persistencia: {err_pers.mean():.2f} °C | "
      f"regresión lineal: {np.abs(y_test.values - pred_test).mean():.2f} °C")

mod_cba = sm.OLS(y_train, sm.add_constant(train[predictores_cba])).fit()
p_cal_cba = mod_cba.predict(sm.add_constant(cal[predictores_cba], has_constant="add")).values
p_test_cba = mod_cba.predict(sm.add_constant(test[predictores_cba], has_constant="add")).values
_, _, q_cba, _ = split_conformal(y_cal.values, p_cal_cba, p_test_cba, ALPHA)

rf = RandomForestRegressor(n_estimators=500, min_samples_leaf=5, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
_, _, q_rf, _ = split_conformal(y_cal.values, rf.predict(X_cal), rf.predict(X_test), ALPHA)

print(f"Ancho del intervalo -> lineal solo Córdoba: {2 * q_cba:.1f} °C | "
      f"lineal con entorno: {2 * q_hat:.1f} °C | random forest con entorno: {2 * q_rf:.1f} °C\n")


# =============================================================================
# 6. COBERTURA POR GRUPOS Y POR NIVEL
# =============================================================================

# Días de frente frío: mañana más de 5 °C más fresco que hoy.
caida = (test["tmax_cba"].values - y_test.values) > 5
print(f"Cobertura en días de frente frío: {cubre[caida].mean():.1%} ({caida.sum()} días)")
print(f"Cobertura en el resto de los días: {cubre[~caida].mean():.1%} ({(~caida).sum()} días)\n")

# Cobertura por mes.
meses = test["fecha_manana"].dt.month.map({12: "diciembre", 1: "enero", 2: "febrero"})
print("Cobertura por mes:")
print(pd.Series(cubre).groupby(meses.values).agg(["mean", "size"])
      .rename(columns={"mean": "cobertura", "size": "días"}), "\n")

# Cobertura para varios niveles nominales.
niveles = [0.80, 0.90, 0.95]
coberturas = []
for nivel in niveles:
    i, s, _, _ = split_conformal(y_cal.values, pred_cal, pred_test, 1 - nivel)
    coberturas.append(np.mean((y_test.values >= i) & (y_test.values <= s)))
    print(f"Nominal {nivel:.0%} -> empírica {coberturas[-1]:.1%}")


# =============================================================================
# 7. GRÁFICOS (se guardan como PNG para las diapositivas)
# =============================================================================

# 7.1 Histograma de los scores de calibración con q_hat.
plt.figure(figsize=(7, 4))
plt.hist(scores, bins=30, color="#4C72B0", edgecolor="white")
plt.axvline(q_hat, color="#C44E52", linewidth=2, label=f"q̂ = {q_hat:.1f} °C")
plt.xlabel("Error absoluto en calibración (°C)")
plt.ylabel("Días")
plt.title("Scores de no conformidad")
plt.legend()
plt.tight_layout()
plt.savefig("/home/laura/Especializacion/EEA/fig1_scores.png", dpi=150)
plt.close()

# 7.2 Último verano de test con la banda de predicción.
ult = (test["temporada"] == test["temporada"].max()).values
fechas = test["fecha_manana"].values[ult]
fuera = ~cubre[ult]
plt.figure(figsize=(10, 4))
plt.fill_between(fechas, inf[ult], sup[ult], color="#4C72B0", alpha=0.25,
                 label="Intervalo conforme 90%")
plt.plot(fechas, pred_test[ult], color="#4C72B0", linewidth=1, label="Predicción")
plt.scatter(fechas, y_test.values[ult], s=12, color="black", label="Observado")
plt.scatter(fechas[fuera], y_test.values[ult][fuera], s=30, color="#C44E52",
            label="Fuera del intervalo")
plt.ylabel("Tmax (°C)")
plt.title(f"Verano {test['temporada'].max()}: Tmax observada e intervalo conforme")
plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4, fontsize=8)
plt.tight_layout()
plt.savefig("/home/laura/Especializacion/EEA/fig2_banda_ultimo_verano.png", dpi=150)
plt.close()

# 7.3 Cobertura nominal vs empírica.
plt.figure(figsize=(5, 5))
plt.plot([0.75, 1], [0.75, 1], "--", color="gray", label="Cobertura perfecta")
plt.scatter(niveles, coberturas, s=60, color="#C44E52", zorder=3, label="Test")
for n_, c_ in zip(niveles, coberturas):
    plt.annotate(f"{c_:.1%}", (n_, c_), textcoords="offset points", xytext=(8, -12))
plt.xlabel("Cobertura nominal")
plt.ylabel("Cobertura empírica")
plt.title("¿Se cumple la garantía?")
plt.legend()
plt.tight_layout()
plt.savefig("/home/laura/Especializacion/EEA/fig3_nominal_vs_empirica.png", dpi=150)
plt.close()

print("\nGráficos guardados: fig1_scores.png, fig2_banda_ultimo_verano.png, "
      "fig3_nominal_vs_empirica.png")