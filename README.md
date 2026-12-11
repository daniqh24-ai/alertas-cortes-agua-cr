# Sistema de alertas de cortes de agua por zona en Costa Rica

Proyecto final — curso Aseguramiento de la Calidad del Producto (ULACIT).
Grupo 6: Yostin Zuñiga Valencia, Antony Solis Jara, Daniela Quirós Hernández, Esteban Watkins Monge.

## Qué incluye este repo

- `src/generar_dataset.py` — genera el dataset simulado de avisos de cortes de agua (6 operadores reales de Costa Rica: AyA, ASADAS, municipalidades, ESPH).
- `src/entrenar_modelo.py` — entrena el Random Forest de criticidad (componente de Inteligencia Artificial) y calcula las métricas reportadas en el artículo.
- `src/explicabilidad.py` — aplica SHAP, LIME e importancia por permutación sobre el modelo.
- `dashboard/app.py` — tablero de consulta en Streamlit (componente de Inteligencia de Negocios): avisos por zona, criticidad por operador, explicación local de cada predicción.
- `docs/` — figuras generadas (SHAP, LIME, capturas del dashboard) y el artículo final.
- `data/` — dataset generado y resultados del modelo (se regenera corriendo los scripts de `src/`).

## Cómo correrlo

```bash
pip install -r requirements.txt
python src/generar_dataset.py
python src/entrenar_modelo.py
python src/explicabilidad.py
streamlit run dashboard/app.py
```

## Nota metodológica

El dataset es simulado: no existe un dataset público, estructurado y a nivel de evento
de cortes de agua en Costa Rica (AyA publica solo boletines no estructurados). El modelo
no usa `duracion_estimada_h` como predictor, para evitar la fuga de información que se
señala en la discusión del artículo (esa variable es la misma con la que se define la
etiqueta `alerta_critica`).
