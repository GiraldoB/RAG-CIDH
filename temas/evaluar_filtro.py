"""¿Ayuda filtrar por tema a la recuperación? Compara, en los conjuntos B (consultas propias) y C (Cuadernillos), la
recuperación densa con e5 sin filtro y restringida a los casos de un tema:

- automático: el tema de la consulta según el modelo NMF (tema_de_texto); si la consulta no tiene tema claro, no se
  filtra. Es lo que haría el buscador solo.
- oráculo: el tema que da el mejor nDCG@10 para esa consulta. Usa los juicios, así que es un techo: simula a un usuario
  que elige bien el tema en el menú. No es una cifra alcanzable sin ayuda del usuario.

La recuperación es la densa de la Tarea 2 (coseno entre la consulta y embeddings.npy), no buscar() completo con BM25 y
RRF: aísla el efecto del filtro. Los subtemas mal extraídos de C (C_EXCLUIDOS) quedan fuera.

Uso: python temas/evaluar_filtro.py > procesado/temas/evaluar_filtro.log 2>&1    (CPU, un par de minutos)
Escribe resultados/t3_filtro_por_consulta.csv y t3_filtro_resumen.csv.
"""
import sys

import numpy as np
import pandas as pd

from temas import BASE_DIR, C_EXCLUIDOS, DIR_DATOS, DIR_TEMAS, SEMILLA

K = 10
B_REMUESTREOS = 1000


def top_k(puntaje, mascara=None, k=K):
    p = puntaje if mascara is None else np.where(mascara, puntaje, -np.inf)
    cand = np.argpartition(-p, min(k, len(p) - 1))[:k]
    cand = cand[np.argsort(-p[cand])]
    return cand[np.isfinite(p[cand])]


def ndcg_recall(ranking, gan, k=K):
    """nDCG@k y Recall@k. El ideal usa todos los relevantes del corpus, con o sin filtro: las cifras son comparables."""
    dcg = sum(gan.get(int(i), 0) / np.log2(pos + 2) for pos, i in enumerate(ranking[:k]))
    ideal = sum(g / np.log2(pos + 2) for pos, g in enumerate(sorted(gan.values(), reverse=True)[:k]))
    rec = sum(1 for i in ranking[:k] if gan.get(int(i), 0) > 0) / len(gan)
    return (dcg / ideal if ideal else 0.0), rec


def oraculo(puntaje, gan, mascaras):
    """Tema cuyo filtro da el mayor nDCG@k (empate: el tema con menos fragmentos elegibles)."""
    mejor = max(mascaras, key=lambda t: (ndcg_recall(top_k(puntaje, mascaras[t]), gan)[0], -mascaras[t].sum()))
    return mejor


def ic_bootstrap(delta, semilla=SEMILLA, b=B_REMUESTREOS):
    """Media de la diferencia pareada y su intervalo del 95 % por bootstrap de consultas."""
    rng = np.random.default_rng(semilla)
    medias = rng.choice(delta, size=(b, len(delta))).mean(1)
    return delta.mean(), np.percentile(medias, 2.5), np.percentile(medias, 97.5)


def cargar_juicios(ch):
    """(conjunto, consulta_id) -> {índice de chunk: ganancia}; igual que en t2_secciones.ipynb."""
    ev = BASE_DIR / "evaluacion"
    idx = pd.Series(np.arange(len(ch)), index=ch["chunk_id"])
    cp, qp = pd.read_csv(ev / "consultas_propias.csv"), pd.read_csv(ev / "qrels_consultas_propias.csv")
    cc, qc = pd.read_csv(ev / "consultas_cuadernillos.csv"), pd.read_csv(ev / "qrels_cuadernillos.csv")
    cc, qc = cc[~cc["consulta_id"].isin(C_EXCLUIDOS)], qc[~qc["consulta_id"].isin(C_EXCLUIDOS)]
    juicios = {}
    for r in qp[qp["relevancia"] > 0].itertuples():
        if r.chunk_id in idx.index:
            juicios.setdefault(("B", r.consulta_id), {})[int(idx[r.chunk_id])] = int(r.relevancia)
    cuerpo = ch[ch["parte"].eq("cuerpo") & ch["parr_ini"].notna()]
    por_doc = {d: g for d, g in cuerpo.groupby("doc_id")}
    for r in qc.itertuples():
        g = por_doc.get(r.doc_id)
        if g is None:
            continue
        for i in g.index[(g["parr_ini"] <= r.num_parrafo) & (g["parr_fin"] >= r.num_parrafo)]:
            d = juicios.setdefault(("C", r.consulta_id), {})
            d[int(i)] = max(d.get(int(i), 0), int(r.relevancia))
    textos = {("B", r.consulta_id): r.consulta for r in cp.itertuples()} | \
             {("C", r.consulta_id): r.consulta for r in cc.itertuples()}
    return juicios, {k: v for k, v in textos.items() if k in juicios}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.path.insert(0, str(BASE_DIR / "clasificacion"))
    from comun import guardar_tabla

    from explorar import cargar_normalizar, pesos_tema

    ch = pd.read_parquet(BASE_DIR / "procesado/caracteristicas/chunks.parquet",
                         columns=["chunk_id", "doc_id", "caso_id", "parte", "parr_ini", "parr_fin"])
    E = np.load(BASE_DIR / "procesado/caracteristicas/embeddings.npy", mmap_mode="r")
    assert len(E) == len(ch)
    juicios, textos = cargar_juicios(ch)
    claves = list(textos)

    z = np.load(DIR_DATOS / "embeddings_consultas_e5.npz")      # caché de la Tarea 2 (prefijo «query: »)
    cache = dict(zip(z["textos"].tolist(), z["emb"]))
    falta = [textos[k] for k in claves if textos[k] not in cache]
    assert not falta, f"consultas sin embedding en el caché: {falta[:3]}"
    Q = np.stack([cache[textos[k]] for k in claves]).astype(np.float32)
    S = np.asarray(E, dtype=np.float32) @ Q.T

    memb = pd.read_parquet(DIR_TEMAS / "casos_temas.parquet")
    casos_ch = ch["caso_id"].to_numpy()
    mascaras = {int(t): np.isin(casos_ch, g["caso_id"].to_numpy()) for t, g in memb.groupby("tema")}
    normalizar = cargar_normalizar()
    W = pesos_tema([normalizar(textos[k]) for k in claves])

    filas = []
    for j, k in enumerate(claves):
        gan, s = juicios[k], S[:, j]
        nd0, rc0 = ndcg_recall(top_k(s), gan)
        t_auto = int(W[j].argmax()) if W[j].max() >= 0.3 else None
        t_or = oraculo(s, gan, mascaras)
        fila = {"conjunto": k[0], "consulta_id": k[1], "consulta": textos[k], "relevantes": len(gan),
                "ndcg_sin": nd0, "recall_sin": rc0, "tema_auto": t_auto, "tema_oraculo": t_or}
        for nombre, t in (("auto", t_auto), ("oraculo", t_or)):
            m = mascaras[t] if t is not None else np.ones(len(ch), bool)
            fila[f"ndcg_{nombre}"], fila[f"recall_{nombre}"] = ndcg_recall(top_k(s, m), gan)
            fila[f"elegibles_{nombre}"] = float(m.mean())
            fila[f"cobertura_{nombre}"] = sum(g for i, g in gan.items() if m[i]) / sum(gan.values())
        filas.append(fila)
    det = pd.DataFrame(filas)
    det.to_csv(BASE_DIR / "procesado/clasificacion/resultados/t3_filtro_por_consulta.csv", index=False)

    resumen = []
    for conj, g in det.groupby("conjunto"):
        for nombre in ("auto", "oraculo"):
            fila = {"conjunto": conj, "filtro": nombre, "consultas": len(g),
                    "con_tema": int(g[f"tema_{nombre}"].notna().sum()),
                    "elegibles_media": g[f"elegibles_{nombre}"].mean(),
                    "cobertura_media": g[f"cobertura_{nombre}"].mean()}
            for met in ("ndcg", "recall"):
                m, lo, hi = ic_bootstrap((g[f"{met}_{nombre}"] - g[f"{met}_sin"]).to_numpy())
                fila |= {f"{met}_sin": g[f"{met}_sin"].mean(), f"{met}_filtro": g[f"{met}_{nombre}"].mean(),
                         f"delta_{met}": m, f"delta_{met}_ic_inf": lo, f"delta_{met}_ic_sup": hi}
            resumen.append(fila)
    tabla = guardar_tabla(pd.DataFrame(resumen).round(4), "t3_filtro_resumen")
    print(tabla.to_string())
    a = det.dropna(subset=["tema_auto"])
    print(f"El tema automático coincide con el del oráculo en {(a.tema_auto == a.tema_oraculo).mean():.2f} "
          f"de las {len(a)} consultas con tema")


if __name__ == "__main__":
    main()
