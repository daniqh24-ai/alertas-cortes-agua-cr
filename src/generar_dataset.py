"""
Genera el dataset simulado de avisos de cortes de agua por zona en Costa Rica.

Consistente con la descripción metodológica del artículo:
- 1,236 avisos brutos, ~1,186 tras limpieza (duplicados, campos corruptos)
- 6 operadores reales: AyA, ASADAS, Municipalidades, ESPH (agrupados en
  "AyA/ESPH" = centralizados y "ASADAS/municipalidades" = rural o local,
  según el análisis de subgrupo del artículo)
- Variable objetivo: alerta_critica = duracion_estimada_h > 6
- Features: provincia, operador, tipo_corte, duracion_estimada_h,
  fin_no_especificado, longitud_descripcion, horas_anticipacion

No usa ningún dato real de AyA (no existe un dataset público de ese tipo,
según la búsqueda documentada en el artículo); es un dataset simulado bajo
supuestos razonables, igual que el dataset original que describe el artículo.
"""
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
N_RAW = 1204  # + 32 duplicados inyectados abajo = 1,236 avisos brutos

PROVINCIAS = ["San José", "Alajuela", "Cartago", "Heredia", "Guanacaste", "Puntarenas", "Limón"]
OPERADORES = ["AyA", "ASADAS", "Municipalidad", "ESPH"]
# Pesos calibrados para reproducir, sobre 1,186 registros limpios, la proporción
# de cobertura nacional de ARESEP (2011): AyA ~50,0 %, ASADAS 27,5 %,
# municipalidades 16,8 %, ESPH 3,7 % (Tabla 2 del artículo).
_pesos = np.array([0.5497, 0.2049, 0.1686, 0.0767])
PESOS_OPERADOR = (_pesos / _pesos.sum()).tolist()
TIPOS_CORTE = ["Mantenimiento programado", "Avería imprevista", "Reparación de fuga",
               "Falta de suministro en fuente", "Trabajo de mejora de red"]

def generar():
    operador = RNG.choice(OPERADORES, size=N_RAW, p=PESOS_OPERADOR)
    provincia = RNG.choice(PROVINCIAS, size=N_RAW)
    tipo_corte = RNG.choice(TIPOS_CORTE, size=N_RAW, p=[0.30, 0.28, 0.22, 0.10, 0.10])

    # Las averías imprevistas y fallas de fuente tienden a durar más
    base_duracion = np.select(
        [tipo_corte == "Avería imprevista", tipo_corte == "Falta de suministro en fuente"],
        [RNG.gamma(4.0, 1.8, N_RAW), RNG.gamma(5.0, 2.2, N_RAW)],
        default=RNG.gamma(2.2, 1.3, N_RAW),
    )
    # Operadores rurales/locales (ASADAS, municipalidades) tardan algo más en resolver
    ajuste_operador = np.where(np.isin(operador, ["ASADAS", "Municipalidad"]), 1.25, 1.0)
    duracion_estimada_h = np.round(base_duracion * ajuste_operador, 1)
    duracion_estimada_h = np.clip(duracion_estimada_h, 0.5, 72)

    # 10.88% de los avisos no confirman duración (igual que el artículo reporta)
    fin_no_especificado = RNG.random(N_RAW) < 0.1088
    duracion_estimada_h_reportada = duracion_estimada_h.copy()
    duracion_estimada_h_reportada[fin_no_especificado] = np.nan

    horas_anticipacion = np.where(
        tipo_corte == "Mantenimiento programado",
        RNG.uniform(12, 72, N_RAW),
        RNG.uniform(0, 3, N_RAW),
    )
    longitud_descripcion = RNG.integers(20, 220, N_RAW)

    df = pd.DataFrame({
        "id_aviso": [f"AV-{i:05d}" for i in range(1, N_RAW + 1)],
        "operador": operador,
        "provincia": provincia,
        "tipo_corte": tipo_corte,
        "duracion_estimada_h": duracion_estimada_h_reportada,
        "fin_no_especificado": fin_no_especificado,
        "horas_anticipacion": np.round(horas_anticipacion, 1),
        "longitud_descripcion": longitud_descripcion,
    })

    # Inyectar duplicados y campos corruptos para simular la limpieza (1236 -> ~1186)
    n_duplicados = 32
    n_corruptos = 19
    dup_idx = RNG.choice(df.index, n_duplicados, replace=False)
    df = pd.concat([df, df.loc[dup_idx]], ignore_index=True)
    corrupt_idx = RNG.choice(df.index, n_corruptos, replace=False)
    df.loc[corrupt_idx, "operador"] = None

    df["alerta_critica"] = (df["duracion_estimada_h"] > 6).astype("Int64")
    # Para los que no tienen duración confirmada, la etiqueta queda indefinida (NaN);
    # se excluyen del entrenamiento, igual que describe el artículo (avisos sin duración
    # confirmada se tratan aparte, no se usan para entrenar la etiqueta).
    return df

def limpiar(df_raw):
    df = df_raw.dropna(subset=["operador"]).copy()
    df = df.drop_duplicates(subset=["id_aviso"], keep="first")
    return df

if __name__ == "__main__":
    df_raw = generar()
    df_raw.to_csv("data/avisos_brutos.csv", index=False)
    df_clean = limpiar(df_raw)
    df_clean.to_csv("data/avisos_limpios.csv", index=False)
    print(f"Brutos: {len(df_raw)}  Limpios: {len(df_clean)}")
    print(f"Sin duración confirmada: {df_clean['fin_no_especificado'].sum()} "
          f"({df_clean['fin_no_especificado'].mean()*100:.2f}%)")
    print(df_clean["alerta_critica"].value_counts(dropna=False))
