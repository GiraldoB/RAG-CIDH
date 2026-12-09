"""Compara los métodos de temas (LDA, NMF, K-means, UMAP + HDBSCAN) con métricas intrínsecas, de estabilidad y de
validación externa. Escribe procesado/clasificacion/resultados/t3_comparacion.csv y las etiquetas de cada
configuración en procesado/temas/.

Uso: python temas/comparar_temas.py > comparar_temas.log 2>&1     (CPU, unos minutos por configuración)
"""
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

from temas import (DIR_TEMAS, SEMILLA, ajustar_hdbscan, ajustar_kmeans, ajustar_lda, ajustar_nmf,
                   asignar_por_centroide, alineacion, cargar_fragmentos, centroides, ctfidf, diversidad,
                   dominancia_caso, etiquetas_articulos, etiquetas_cuadernillos, matriz_conteos, nombres_propios, npmi,
                   palabras_clave, reducir_umap, tema_dominante, temas_por_caso, vocabulario)

sys.path.insert(0, "clasificacion")
from comun import guardar_tabla  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
SEMILLAS = (SEMILLA, SEMILLA + 1, SEMILLA + 2)    # la primera da las métricas; las otras, la estabilidad
K = (20, 30, 40, 60)
MIN_TAM = (100, 150, 250)

d, X = cargar_fragmentos()
vocab = vocabulario(d["texto_normalizado"], d["caso_id"], excluir=nombres_propios(d["texto"]))
M = matriz_conteos(d["texto_normalizado"], vocab)
casos = d["caso_id"].to_numpy()
Y_art, Y_cuad = etiquetas_articulos(), etiquetas_cuadernillos()
un_cuad = Y_cuad[Y_cuad.sum(1) == 1].idxmax(axis=1)     # casos citados en un solo Cuadernillo
print(f"{len(d)} fragmentos, {d.caso_id.nunique()} casos, vocabulario de {len(vocab)} términos", flush=True)
DIR_TEMAS.mkdir(parents=True, exist_ok=True)

umap_por_semilla = {}


def correr(metodo, param, semilla):
    """Devuelve (etiquetas, etiquetas sin ruido, palabras clave)."""
    if metodo == "lda":
        etq, comp = ajustar_lda(M, param, semilla)
        return etq, etq, palabras_clave(comp, vocab)
    if metodo == "nmf":
        etq, comp = ajustar_nmf(M, param, semilla)[:2]
        return etq, etq, palabras_clave(comp, vocab)
    if metodo == "kmeans":
        etq = ajustar_kmeans(X, param, semilla)
    else:
        if semilla not in umap_por_semilla:
            umap_por_semilla[semilla] = reducir_umap(X, semilla)
        etq = ajustar_hdbscan(umap_por_semilla[semilla], param)
    temas, W = ctfidf(M, etq)
    llenas = etq.copy()
    if (etq < 0).any():
        t, C = centroides(X, etq)
        llenas[etq < 0] = asignar_por_centroide(X[etq < 0], t, C)
    return etq, llenas, palabras_clave(W, vocab)


filas = []
configs = [(m, k) for m in ("lda", "nmf", "kmeans") for k in K] + [("umap_hdbscan", t) for t in MIN_TAM]
for metodo, param in configs:
    t0 = time.time()
    corridas = [correr(metodo, param, s) for s in SEMILLAS]
    etq, llenas, pals = corridas[0]
    memb = temas_por_caso(llenas, casos)
    dom = tema_dominante(llenas, casos)
    al_art, al_cuad = alineacion(memb, Y_art), alineacion(memb, Y_cuad)
    comunes = un_cuad.index.intersection(dom.index)
    filas.append({
        "metodo": metodo, "parametro": param, "n_temas": len(set(etq) - {-1}), "ruido": float((etq < 0).mean()),
        "npmi": float(npmi(pals, M, vocab).mean()), "diversidad": diversidad(pals),
        "dominancia_caso": dominancia_caso(etq, casos),
        "casos_por_tema_mediana": float(memb.groupby("tema").size().median()),
        "temas_por_caso_media": float(memb.groupby("caso_id").size().mean()),
        "f1_articulos": al_art.f1.mean(), "f1_articulos_base": al_art.f1_base.mean(),
        "f1_cuadernillos": al_cuad.f1.mean(), "f1_cuadernillos_base": al_cuad.f1_base.mean(),
        "ami_cuadernillos": adjusted_mutual_info_score(un_cuad[comunes], dom[comunes]),
        "estabilidad_ari": float(np.mean([adjusted_rand_score(etq, c[0]) for c in corridas[1:]])),
        "segundos": round(time.time() - t0)})
    np.save(DIR_TEMAS / f"etiquetas_{metodo}_{param}.npy", etq)
    print(pd.Series(filas[-1]).to_string(), flush=True)
    for i, p in enumerate(pals[:8]):
        print(f"  tema {i}: {' '.join(p)}")
    print(flush=True)

d[["chunk_id", "caso_id", "doc_id", "seccion_canonica"]].to_parquet(DIR_TEMAS / "fragmentos.parquet")
tabla = guardar_tabla(pd.DataFrame(filas).round(4), "t3_comparacion")
print(tabla.to_string())
