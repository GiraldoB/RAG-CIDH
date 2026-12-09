"""Ajusta el modelo de temas elegido en t3_comparacion.csv (NMF con 20 temas) y guarda lo que usan el buscador y el
artículo:

- procesado/temas/modelo_nmf.joblib        vocabulario, TF-IDF y NMF (para asignar tema a textos nuevos)
- procesado/temas/fragmentos_temas.parquet tema y peso de cada fragmento de Hechos y Fondo
- procesado/temas/casos_temas.parquet      temas de cada caso (un caso puede tener varios)
- procesado/temas/fichas/                  una ficha por tema, para ponerles nombre (temas/revision/)
- resultados/t3_palabras_clave.csv, t3_alineacion_articulos.csv, t3_alineacion_cuadernillos.csv

Uso: python temas/ajustar_final.py > ajustar_final.log 2>&1      (CPU, menos de un minuto)
"""
import sys

import joblib
import numpy as np
import pandas as pd

from temas import (DIR_TEMAS, SEMILLA, ajustar_nmf, alineacion, cargar_fragmentos, escribir_fichas, etiquetas_articulos,
                   etiquetas_cuadernillos, matriz_conteos, nombres_propios, npmi, palabras_clave, temas_por_caso,
                   vocabulario)

sys.path.insert(0, "clasificacion")
from comun import guardar_tabla  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
K = 20

d, X = cargar_fragmentos()
excluidos = nombres_propios(d["texto"])
vocab = vocabulario(d["texto_normalizado"], d["caso_id"], excluir=excluidos)
M = matriz_conteos(d["texto_normalizado"], vocab)
etiquetas, comp, W, (tfidf, nmf) = ajustar_nmf(M, K, SEMILLA)
pals = palabras_clave(comp, vocab)
DIR_TEMAS.mkdir(parents=True, exist_ok=True)
joblib.dump({"vocab": vocab, "tfidf": tfidf, "nmf": nmf, "k": K, "excluidos": sorted(excluidos)},
            DIR_TEMAS / "modelo_nmf.joblib")

# peso: proporción del tema en el fragmento (fila de W normalizada)
Wn = W / np.maximum(W.sum(1, keepdims=True), 1e-12)
frag = d[["chunk_id", "doc_id", "caso_id", "seccion_canonica"]].assign(tema=etiquetas, peso=Wn.max(1).round(4))
frag.to_parquet(DIR_TEMAS / "fragmentos_temas.parquet")
memb = temas_por_caso(etiquetas, d["caso_id"])
memb.to_parquet(DIR_TEMAS / "casos_temas.parquet")

claves = pd.DataFrame({"tema": range(K), "palabras_clave": [" ".join(p) for p in pals],
                       "fragmentos": np.bincount(etiquetas[etiquetas >= 0], minlength=K),
                       "casos": memb.groupby("tema").size().reindex(range(K), fill_value=0).to_numpy(),
                       "npmi": npmi(pals, M, vocab).round(4)})
guardar_tabla(claves.set_index("tema"), "t3_palabras_clave")
guardar_tabla(alineacion(memb, etiquetas_articulos()).round(4).set_index("etiqueta"), "t3_alineacion_articulos")
guardar_tabla(alineacion(memb, etiquetas_cuadernillos()).round(4).set_index("etiqueta"), "t3_alineacion_cuadernillos")

# Los fragmentos representativos son los de mayor peso del tema: se pasa Wn como espacio para escribir_fichas
escribir_fichas(d, Wn, etiquetas, pals, DIR_TEMAS / "fichas")

print(f"{len(vocab)} términos ({len(excluidos)} nombres propios fuera), {K} temas, ruido {np.mean(etiquetas < 0):.4f}")
print(claves.to_string())
print(f"Casos con al menos un tema: {memb.caso_id.nunique()} de {d.caso_id.nunique()}")
