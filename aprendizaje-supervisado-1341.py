
# ============================================================
# UIII - ACT 10
# EJERCICIO 36
# DETECCION DE ANEMIA MEDIANTE BIOMETRIA HEMATICA
# APRENDIZAJE SEMISUPERVISADO
#
# Nombre: Valeria Yaretzi Lopez Martinez
# Matricula: 1341
# Numero de lista: 36
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.semi_supervised import SelfTrainingClassifier

# ============================================================
# 1. CONFIGURACION DE CARPETAS
# ============================================================

CARPETA_BASE = os.path.dirname(os.path.abspath(__file__))

CARPETA_DATOS = os.path.join(
    CARPETA_BASE, "datos-1341"
)

CARPETA_RESULTADOS = os.path.join(
    CARPETA_BASE, "resultados-1341"
)

os.makedirs(CARPETA_DATOS, exist_ok=True)
os.makedirs(CARPETA_RESULTADOS, exist_ok=True)

print("==============================================")
print("DETECCION DE ANEMIA - EJERCICIO 36")
print("==============================================")


# ============================================================
# 2. DICCIONARIO DE DATOS DEL EJERCICIO 36
# ============================================================

datos_anemia = {

    "Analisis_ID": [
        f"LAB-{i:03d}" for i in range(1, 13)
    ],

    "Hemoglobina_g_dL": [
        14.5, 15.0, 8.5, 9.0,
        14.8, 14.2, 15.2, 14.6,
        8.2, 9.2, 8.8, 8.0
    ],

    "Hematocrito_Pct": [
        44, 46, 27, 29,
        45, 43, 47, 44,
        26, 30, 28, 25
    ],

    "Etiqueta": [
        0, 0, 1, 1,
        -1, -1, -1, -1,
        -1, -1, -1, -1
    ]
}

df = pd.DataFrame(datos_anemia)

print("\n--- DATOS ORIGINALES ---")
print(df)


# ============================================================
# 3. GUARDAR DATOS ORIGINALES
# ============================================================

ruta_datos = os.path.join(
    CARPETA_DATOS,
    "datos-anemia-1341.csv"
)

df.to_csv(ruta_datos, index=False)

print("\nDatos originales guardados correctamente.")


# ============================================================
# 4. PREPARAR LAS VARIABLES
# ============================================================

print("\n--- PREPARANDO LOS DATOS ---")

X = df[
    [
        "Hemoglobina_g_dL",
        "Hematocrito_Pct"
    ]
]

y = df["Etiqueta"]

# Estandarizar las variables
scaler = StandardScaler()

X_escalado = scaler.fit_transform(X)

print("Variables estandarizadas correctamente.")


# ============================================================
# 5. CREAR EL MODELO RANDOM FOREST
# ============================================================

print("\n--- CONFIGURANDO RANDOM FOREST ---")

modelo_base = RandomForestClassifier(
    random_state=42
)


# ============================================================
# 6. ENTRENAMIENTO SEMISUPERVISADO
# ============================================================

print("\n--- ENTRENANDO SELF TRAINING CLASSIFIER ---")

modelo = SelfTrainingClassifier(
    estimator=modelo_base,
    threshold=0.80,
    verbose=True
)

modelo.fit(
    X_escalado,
    y
)

print("\nEntrenamiento terminado correctamente.")


# ============================================================
# 7. CLASIFICAR LOS REGISTROS SIN ETIQUETAR
# ============================================================

print("\n--- RESULTADOS DE LOS 8 REGISTROS SIN ETIQUETAR ---")

# Obtener predicciones
df["Etiqueta_Predicha"] = modelo.predict(X_escalado)

# Seleccionar los registros que originalmente tenían -1
registros_sin_etiquetar = df[
    df["Etiqueta"] == -1
].copy()

# Convertir las etiquetas a nombres
registros_sin_etiquetar["Clasificacion"] = (
    registros_sin_etiquetar["Etiqueta_Predicha"]
    .map({
        0: "Normal",
        1: "Anemia"
    })
)

print(
    registros_sin_etiquetar[
        [
            "Analisis_ID",
            "Hemoglobina_g_dL",
            "Hematocrito_Pct",
            "Etiqueta_Predicha",
            "Clasificacion"
        ]
    ].to_string(index=False)
)


# ============================================================
# 8. GUARDAR RESULTADOS EN CSV
# ============================================================

ruta_resultados = os.path.join(
    CARPETA_RESULTADOS,
    "resultados-anemia-1341.csv"
)

df.to_csv(
    ruta_resultados,
    index=False
)

ruta_sin_etiquetar = os.path.join(
    CARPETA_RESULTADOS,
    "registros-clasificados-1341.csv"
)

registros_sin_etiquetar.to_csv(
    ruta_sin_etiquetar,
    index=False
)

print("\nArchivos CSV guardados correctamente.")


# ============================================================
# 9. GRAFICA DE DISPERSION
# ============================================================

print("\n--- GENERANDO GRAFICA ---")

df["Nombre_Etiqueta"] = df[
    "Etiqueta_Predicha"
].map({
    0: "Normal",
    1: "Anemia"
})

plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=df,
    x="Hemoglobina_g_dL",
    y="Hematocrito_Pct",
    hue="Nombre_Etiqueta",
    palette={
        "Normal": "dodgerblue",
        "Anemia": "crimson"
    },
    s=130
)

plt.title(
    "Ejercicio 36 - Deteccion de anemia",
    fontsize=14
)

plt.xlabel("Hemoglobina (g/dL)")
plt.ylabel("Hematocrito (%)")

plt.legend(title="Clasificacion")

plt.grid(
    True,
    linestyle="--",
    alpha=0.5
)

plt.tight_layout()

ruta_grafica = os.path.join(
    CARPETA_RESULTADOS,
    "grafica-anemia-1341.png"
)

plt.savefig(
    ruta_grafica,
    dpi=150,
    bbox_inches="tight"
)

print("Grafica guardada correctamente.")

plt.show()


# ============================================================
# 10. FINALIZAR PROGRAMA
# ============================================================

print("\n==============================================")
print("PROCESO COMPLETADO")
print("==============================================")

print("Datos:", CARPETA_DATOS)
print("Resultados:", CARPETA_RESULTADOS)

print("----------------------------------------------")
print("Nombre: Valeria Yaretzi Lopez Martinez")
print("Matricula: 1341")
print("Numero de lista: 36")
print("Ejercicio asignado: 36")
print("----------------------------------------------")
