# EEA_Trabajo_Final
README
 · MD
Predicción conforme aplicada a la temperatura máxima de verano en Córdoba

Trabajo final de Enfoque Estadístico del Aprendizaje. Autores: Laura Aldeco y Ernesto Petino.

Una serie de videos tutoriales que explican la predicción conforme (conformal prediction), un método para construir intervalos de predicción con cobertura garantizada para cualquier modelo, sin suponer una distribución para los errores. El método se aplica a un caso real: pronosticar la temperatura máxima (Tmax) del día siguiente en Córdoba, Argentina, durante el verano (diciembre a febrero).

Contenido
pc_base_entorno.py: Ejemplo básico: regresión lineal con datos de superficie de Córdoba y 5 puntos del entorno, y split conformal clásico
pc_variantes.py:	Versión variantes: variables en altura en 8 puntos, Elastic Net y split conformal normalizado y asimétrico

Parte 1: método básico
Variable a predecir: Tmax de Córdoba del día t+1, veranos 1991–2025.
Predictores (día t): Tmax, Tmin, presión, cambio de presión, punto de rocío y dirección del viento en Córdoba; Tmax y diferencia de presión con Córdoba en Santa Rosa, Neuquén, Mendoza, Santiago del Estero y Rosario; ciclo estacional.
Partición por veranos: entrenamiento 1991–2011, calibración 2012–2018, test 2019–2025.
Modelo: regresión lineal (OLS).
Intervalo: split conformal con error absoluto (mismo ancho todos los días).
Datos: ERA5 a través de la API histórica de Open-Meteo. El script descarga los datos la primera vez (unos segundos por punto) y los guarda en CSV.

Requisitos: requests, pandas, numpy, statsmodels, scikit-learn, matplotlib. Para el mapa: pyshp.

bash
pip install requests pandas numpy statsmodels scikit-learn matplotlib pyshp
python pc_base_entorno.py
python mapa_puntos.py

Si la API de Open-Meteo responde con error 429 (límite de uso), esperar unos minutos y volver a correr: los puntos ya descargados quedan guardados.

Parte 2: versión variantes
Variable a predecir: Tmax de Córdoba del día t, veranos 1980–2025 (46 veranos).
Predictores: temperatura, altura geopotencial, humedad específica y viento en 850, 700 y 500 hPa, más viento en 250 hPa, en 8 puntos (Córdoba, Mendoza, Santa Rosa, Neuquén, Comodoro Rivadavia, Buenos Aires, Resistencia y Salta), a las 12 UTC del día anterior y 00 UTC del día t, más ciclo estacional: 254 predictores.
Partición por veranos: entrenamiento 1980–2009, calibración 2010–2017, test 2018–2025.
Modelo: Elastic Net con validación cruzada agrupada por verano, más un segundo Elastic Net que estima la incertidumbre de cada día (σ̂).
Intervalos: split conformal clásico, normalizado simétrico y normalizado asimétrico.

Cómo correrlo:
El notebook está pensado para Google Colab y guarda los datos en Google Drive (lo monta al inicio, cambiar si se corre local).
La primera descarga de los predictores desde ARCO-ERA5 puede tardar. Cada verano se guarda en un archivo parquet en Drive, así que en las corridas siguientes se lee desde esa caché.
La última celda es la versión final consolidada y lee los datos desde la caché: antes hay que correr las celdas de descarga.
Datos
ERA5 (Hersbach et al., 2020), reanálisis del ECMWF.
Open-Meteo Historical Weather API (open-meteo.com): Tmax y variables de superficie en puntos.
ARCO-ERA5 (repositorio público de Google Cloud): variables en niveles de presión.
Natural Earth: contornos de países para el mapa.
