"""
Explicabilidad del modelo: SHAP (global y local) y LIME (local), además de la
importancia por permutación ya existente. Guarda figuras en docs/figuras/ y
un resumen numérico en data/explicabilidad.json.
"""
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.inspection import permutation_importance

CAT_COLS = ["operador", "provincia", "tipo_corte"]
NUM_COLS = ["horas_anticipacion", "longitud_descripcion", "fin_no_especificado"]

def main():
    pipe = joblib.load("data/modelo_rf.joblib")
    test_df = pd.read_csv("data/test_predicciones.csv")
    X_test = test_df[CAT_COLS + NUM_COLS]
    y_test = test_df["alerta_critica"]

    pre = pipe.named_steps["pre"]
    clf = pipe.named_steps["clf"]
    X_test_enc = pre.transform(X_test)
    feature_names = pre.get_feature_names_out()

    # --- Importancia por permutación (ya existente, se recalcula para que
    # sea consistente con el modelo nuevo) ---
    perm = permutation_importance(pipe, X_test, y_test, n_repeats=20, random_state=42, n_jobs=-1)
    perm_importances = sorted(
        zip(X_test.columns, perm.importances_mean), key=lambda x: -x[1]
    )

    # --- SHAP (TreeExplainer sobre el RandomForest ya codificado) ---
    explainer = shap.TreeExplainer(clf)
    shap_values = explainer.shap_values(X_test_enc, check_additivity=False)
    # shap_values puede venir como lista [clase0, clase1] o array 3D según versión
    if isinstance(shap_values, list):
        shap_vals_pos = shap_values[1]
    elif shap_values.ndim == 3:
        shap_vals_pos = shap_values[:, :, 1]
    else:
        shap_vals_pos = shap_values

    plt.figure()
    shap.summary_plot(shap_vals_pos, X_test_enc, feature_names=feature_names, show=False, max_display=10)
    plt.tight_layout()
    plt.savefig("docs/figuras/shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    mean_abs_shap = np.abs(shap_vals_pos).mean(axis=0)
    shap_importances = sorted(zip(feature_names, mean_abs_shap), key=lambda x: -x[1])

    # --- LIME (una explicación local de ejemplo: el aviso con mayor probabilidad
    # predicha de ser crítico) ---
    idx_ejemplo = int(test_df["proba"].values.argmax())
    lime_explainer = LimeTabularExplainer(
        training_data=pre.transform(X_test).toarray() if hasattr(pre.transform(X_test), "toarray") else np.asarray(X_test_enc),
        feature_names=list(feature_names),
        class_names=["normal", "crítico"],
        discretize_continuous=True,
        mode="classification",
    )

    def predict_fn(arr):
        return clf.predict_proba(arr)

    x_row = X_test_enc[idx_ejemplo]
    x_row = x_row.toarray()[0] if hasattr(x_row, "toarray") else np.asarray(x_row).ravel()
    lime_exp = lime_explainer.explain_instance(x_row, predict_fn, num_features=8)
    fig = lime_exp.as_pyplot_figure()
    fig.tight_layout()
    fig.savefig("docs/figuras/lime_ejemplo.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    lime_list = lime_exp.as_list()
    aviso_id = test_df.iloc[idx_ejemplo]["id_aviso"]
    proba_ejemplo = float(test_df.iloc[idx_ejemplo]["proba"])

    resumen = {
        "permutation_top5": [{"feature": f, "importancia": round(float(v), 4)} for f, v in perm_importances[:5]],
        "shap_top5": [{"feature": f, "importancia_media_abs": round(float(v), 4)} for f, v in shap_importances[:5]],
        "lime_ejemplo": {
            "id_aviso": str(aviso_id),
            "probabilidad_critico": round(proba_ejemplo, 3),
            "factores": [{"condicion": c, "contribucion": round(float(w), 4)} for c, w in lime_list],
        },
    }
    with open("data/explicabilidad.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, ensure_ascii=False, indent=2)
    print(json.dumps(resumen, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
