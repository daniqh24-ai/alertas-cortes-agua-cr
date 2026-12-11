"""
Entrena el Random Forest de criticidad y guarda métricas, modelo y splits
para que el dashboard y el notebook de explicabilidad los reutilicen.
"""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

RNG_SEED = 42

CAT_COLS = ["operador", "provincia", "tipo_corte"]
NUM_COLS = ["horas_anticipacion", "longitud_descripcion", "fin_no_especificado"]


def cargar_datos():
    df = pd.read_csv("data/avisos_limpios.csv")
    # Solo avisos con duración confirmada tienen etiqueta válida
    df = df.dropna(subset=["alerta_critica"]).copy()
    df["fin_no_especificado"] = df["fin_no_especificado"].astype(int)
    X = df[CAT_COLS + NUM_COLS]
    y = df["alerta_critica"].astype(int)
    meta = df[["id_aviso", "operador", "provincia"]]
    return X, y, meta, df


def construir_pipeline():
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
    ], remainder="passthrough")
    clf = RandomForestClassifier(
        n_estimators=300, max_depth=None, min_samples_leaf=2,
        class_weight="balanced", random_state=RNG_SEED, n_jobs=-1,
    )
    return Pipeline([("pre", pre), ("clf", clf)])


def metrics_dict(y_true, y_pred, y_proba):
    return {
        "precision": round(precision_score(y_true, y_pred), 3),
        "recall": round(recall_score(y_true, y_pred), 3),
        "f1": round(f1_score(y_true, y_pred), 3),
        "auc": round(roc_auc_score(y_true, y_proba), 3),
        "n": int(len(y_true)),
    }


def main():
    X, y, meta, df_full = cargar_datos()

    X_train, X_temp, y_train, y_temp, meta_train, meta_temp = train_test_split(
        X, y, meta, test_size=0.30, stratify=y, random_state=RNG_SEED
    )
    X_val, X_test, y_val, y_test, meta_val, meta_test = train_test_split(
        X_temp, y_temp, meta_temp, test_size=0.50, stratify=y_temp, random_state=RNG_SEED
    )

    pipe = construir_pipeline()
    pipe.fit(X_train, y_train)

    # 5-fold CV sobre train+val (igual que el artículo)
    X_cv = pd.concat([X_train, X_val])
    y_cv = pd.concat([y_train, y_val])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RNG_SEED)
    cv_res = cross_validate(
        construir_pipeline(), X_cv, y_cv, cv=skf,
        scoring=["precision", "recall", "f1", "roc_auc"], n_jobs=-1,
    )
    cv_summary = {k.replace("test_", ""): [round(float(v), 3) for v in cv_res[k]] for k in cv_res if k.startswith("test_")}

    y_pred_test = pipe.predict(X_test)
    y_proba_test = pipe.predict_proba(X_test)[:, 1]
    overall = metrics_dict(y_test, y_pred_test, y_proba_test)

    # Línea base: siempre predice clase mayoritaria
    y_base_pred = np.zeros_like(y_test)
    baseline = {
        "precision": 0.0, "recall": 0.0, "f1": 0.0, "auc": 0.5, "n": int(len(y_test)),
    }

    # Subgrupos
    operador_test = meta_test["operador"].values
    centralizados = np.isin(operador_test, ["AyA", "ESPH"])
    rurales = ~centralizados

    sub_central = metrics_dict(y_test[centralizados], y_pred_test[centralizados], y_proba_test[centralizados])
    sub_rural = metrics_dict(y_test[rurales], y_pred_test[rurales], y_proba_test[rurales])

    cm = confusion_matrix(y_test, y_pred_test).tolist()

    resultados = {
        "baseline": baseline,
        "random_forest_global": overall,
        "ayA_esph_centralizados": sub_central,
        "asadas_municipalidades_rural": sub_rural,
        "cv_5fold": cv_summary,
        "cv_f1_mean": round(float(np.mean(cv_res["test_f1"])), 3),
        "cv_auc_mean": round(float(np.mean(cv_res["test_roc_auc"])), 3),
        "confusion_matrix": {"labels": ["Normal", "Crítico"], "matrix": cm},
        "split_sizes": {"train": len(X_train), "val": len(X_val), "test": len(X_test)},
    }

    with open("data/resultados_modelo.json", "w", encoding="utf-8") as f:
        json.dump(resultados, f, ensure_ascii=False, indent=2)

    joblib.dump(pipe, "data/modelo_rf.joblib")
    X_test.assign(alerta_critica=y_test.values, id_aviso=meta_test["id_aviso"].values,
                  pred=y_pred_test, proba=y_proba_test).to_csv("data/test_predicciones.csv", index=False)
    df_full.to_csv("data/avisos_dashboard.csv", index=False)

    print(json.dumps(resultados, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
