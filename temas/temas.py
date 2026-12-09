"""Temas no supervisados de las sentencias (entrega final).

Se ajustan sobre los fragmentos de Hechos y Fondo: el resto (trámite, reparaciones, resolutivos) se repite en todos
los casos y se llevaría los temas. Ningún método ve etiquetas; los artículos violados y los Cuadernillos de la Corte
solo se usan después, para validar.

Uso:
    import sys; sys.path.append("temas")
    from temas import *
    d, X = cargar_fragmentos()
    vocab = vocabulario(d.texto_normalizado, d.caso_id)
    etiquetas, Z = ajustar_umap_hdbscan(X, 150)
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "clasificacion"))
from comun import BASE_DIR, DIR_DATOS, SEMILLA  # noqa: E402

SECCIONES_TEMAS = ("Hechos", "Fondo")
MIN_CASOS_TERMINO = 10     # un término debe aparecer en al menos 10 casos: así salen nombres de víctimas y lugares
MAX_FRAC_CASOS = 0.6       # y en no más del 60 % de los casos: «corte», «estado», «derecho» no dicen el tema
# Solo palabras de 3 letras o más: deja fuera «art_8_1», para que las citas de artículos no hagan los temas
# (los artículos violados son la validación externa).
PATRON_TOKEN = r"(?u)\b[^\W\d_]{3,}\b"
DIR_TEMAS = BASE_DIR / "procesado" / "temas"


# ── Datos ──
def cargar_fragmentos(secciones=SECCIONES_TEMAS):
    """Fragmentos de la Tarea 2 de las secciones dadas y sus embeddings e5 sin cabecera (normalizados).
    Devuelve (df, X) con las filas alineadas."""
    df = pd.read_parquet(DIR_DATOS / "secciones.parquet")
    ids = json.load(open(DIR_DATOS / "embeddings_t2_e5_sin_cabecera_ids.json", encoding="utf-8"))
    E = np.load(DIR_DATOS / "embeddings_t2_e5_sin_cabecera.npy", mmap_mode="r")
    pos = {c: i for i, c in enumerate(ids)}
    if secciones is not None:
        df = df[df["seccion_canonica"].isin(secciones)]
    df = df.reset_index(drop=True)
    X = np.asarray(E[[pos[c] for c in df["chunk_id"]]], dtype=np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return df, X


def nombres_propios(textos, umbral=0.9, min_apariciones=20):
    """Palabras que, fuera del inicio de una oración, aparecen con mayúscula inicial al menos el umbral de las veces:
    nombres de personas, lugares y países. Se buscan en el texto original (los lemas están en minúsculas)."""
    total, mayus = Counter(), Counter()
    for texto in textos:
        inicio = True
        for tok in re.findall(r"[^\W\d_]+|[.!?:;]", texto):
            if tok in ".!?:;":
                inicio = True
                continue
            if not inicio:
                low = tok.lower()
                total[low] += 1
                mayus[low] += tok[0].isupper()
            inicio = False
    return {w for w, n in total.items() if n >= min_apariciones and mayus[w] / n >= umbral}


def vocabulario(textos, casos, min_casos=MIN_CASOS_TERMINO, max_frac=MAX_FRAC_CASOS, excluir=()):
    """Términos que aparecen en al menos min_casos casos y en no más de max_frac de ellos, salvo los de excluir."""
    por_caso = pd.Series(list(textos)).groupby(np.asarray(casos)).agg(" ".join)
    cv = CountVectorizer(token_pattern=PATRON_TOKEN, min_df=min_casos, max_df=max_frac, binary=True).fit(por_caso)
    excluir = set(excluir)
    return np.array([w for w in cv.get_feature_names_out() if w not in excluir])


def matriz_conteos(textos, vocab):
    return CountVectorizer(token_pattern=PATRON_TOKEN, vocabulary=vocab).transform(textos).tocsr()


# ── Métodos ──
def ajustar_lda(M, k, semilla=SEMILLA):
    """LDA sobre conteos. Devuelve (etiqueta dura por fragmento, matriz tema × término)."""
    from sklearn.decomposition import LatentDirichletAllocation
    lda = LatentDirichletAllocation(n_components=k, learning_method="online", batch_size=1024, max_iter=10,
                                    random_state=semilla, n_jobs=-1)
    theta = lda.fit_transform(M)
    return theta.argmax(1), lda.components_


def ajustar_nmf(M, k, semilla=SEMILLA):
    """NMF sobre TF-IDF. Los fragmentos sin ningún término del vocabulario quedan como ruido (-1).
    Devuelve (etiquetas, matriz tema × término, pesos fragmento × tema, (tfidf, nmf) para transformar textos nuevos)."""
    from sklearn.decomposition import NMF
    tfidf = TfidfTransformer(sublinear_tf=True)
    T = tfidf.fit_transform(M)
    nmf = NMF(n_components=k, init="nndsvda", max_iter=400, random_state=semilla)
    W = nmf.fit_transform(T)
    etiquetas = W.argmax(1)
    etiquetas[W.sum(1) == 0] = -1
    return etiquetas, nmf.components_, W, (tfidf, nmf)


def ajustar_kmeans(X, k, semilla=SEMILLA):
    from sklearn.cluster import KMeans
    return KMeans(n_clusters=k, n_init=3, random_state=semilla).fit_predict(X)


def reducir_umap(X, semilla=SEMILLA, n_vecinos=15, dims=5):
    import umap
    return umap.UMAP(n_neighbors=n_vecinos, n_components=dims, min_dist=0.0, metric="cosine",
                     random_state=semilla).fit_transform(X)


def ajustar_hdbscan(Z, min_tam, min_muestras=10):
    """HDBSCAN sobre la proyección UMAP. -1 es ruido: fragmentos que no caen en ningún tema denso."""
    from sklearn.cluster import HDBSCAN
    return HDBSCAN(min_cluster_size=min_tam, min_samples=min_muestras).fit_predict(Z)


def temas_validos(etiquetas):
    return sorted(int(t) for t in np.unique(etiquetas) if t >= 0)


def ctfidf(M, etiquetas):
    """c-TF-IDF (Grootendorst, 2022): cada tema es un documento con todos sus fragmentos.
    Devuelve (temas, matriz tema × término)."""
    temas = temas_validos(etiquetas)
    T = np.vstack([np.asarray(M[etiquetas == t].sum(0)).ravel() for t in temas]).astype(float)
    tf = T / np.maximum(T.sum(1, keepdims=True), 1)
    idf = np.log(1 + T.sum() / len(temas) / np.maximum(T.sum(0), 1))
    return temas, tf * idf


def palabras_clave(pesos, vocab, n=10):
    """Las n palabras de más peso de cada fila de una matriz tema × término."""
    return [[vocab[j] for j in np.argsort(-fila)[:n]] for fila in pesos]


def centroides(X, etiquetas):
    temas = temas_validos(etiquetas)
    C = np.vstack([X[etiquetas == t].mean(0) for t in temas])
    return temas, C / np.linalg.norm(C, axis=1, keepdims=True)


def asignar_por_centroide(X, temas, C):
    """Tema más cercano (coseno) de cada fila de X. Sirve para el ruido de HDBSCAN, las otras secciones y las consultas."""
    return np.asarray(temas)[(X @ C.T).argmax(1)]


def escribir_fichas(d, X, etiquetas, palabras, carpeta, n_fragmentos=4, n_casos=8):
    """Una ficha .md por tema (palabras clave, casos principales, fragmentos más cercanos al centro) para que una
    persona o un LLM le ponga nombre. palabras: lista alineada con temas_validos(etiquetas)."""
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    temas, C = centroides(X, etiquetas)
    for t, c, pals in zip(temas, C, palabras):
        idx = np.flatnonzero(etiquetas == t)
        cerca = idx[np.argsort(-(X[idx] @ c))[:n_fragmentos]]
        top = d["caso_id"].iloc[idx].value_counts().head(n_casos)
        lineas = [f"# Tema {t}", "", f"**Fragmentos:** {len(idx)} de {d['caso_id'].iloc[idx].nunique()} casos", "",
                  f"**Palabras clave:** {', '.join(pals)}", "", "**Casos con más fragmentos:**", ""]
        lineas += [f"- {caso} ({n})" for caso, n in top.items()]
        lineas += ["", "**Fragmentos representativos:**", ""]
        for i in cerca:
            f = d.iloc[i]
            lineas += [f"> ({f['caso_id']}, {int(f['anio']) if pd.notna(f['anio']) else 's. f.'}, "
                       f"{f['seccion_canonica']}) {f['texto']}", ""]
        (carpeta / f"tema_{t:03d}.md").write_text("\n".join(lineas), encoding="utf-8")


# ── Métricas intrínsecas ──
def npmi(palabras, B, vocab):
    """Coherencia NPMI de cada tema, con coocurrencia en el mismo fragmento. B: matriz binaria fragmento × término."""
    B = (B > 0).astype(np.float32).tocsc()
    idx = {w: i for i, w in enumerate(vocab)}
    N = B.shape[0]
    res = []
    for pals in palabras:
        S = B[:, [idx[w] for w in pals]]
        co = (S.T @ S).toarray() / N
        p = np.diag(co)
        vals = []
        for a in range(len(pals)):
            for b in range(a + 1, len(pals)):
                pij = co[a, b]
                if pij == 0:
                    vals.append(-1.0)
                elif pij >= 1:
                    vals.append(1.0)
                else:
                    vals.append(np.log(pij / (p[a] * p[b])) / -np.log(pij))
        res.append(float(np.mean(vals)))
    return np.array(res)


def diversidad(palabras):
    """Proporción de palabras clave distintas entre todos los temas (1 = ningún tema repite palabras)."""
    todas = [w for pals in palabras for w in pals]
    return len(set(todas)) / len(todas)


def dominancia_caso(etiquetas, casos, umbral=0.5):
    """Proporción de temas en los que un solo caso aporta más de la mitad de los fragmentos: temas que son un caso."""
    d = pd.DataFrame({"t": etiquetas, "caso": np.asarray(casos)})
    d = d[d.t >= 0]
    top = d.groupby("t")["caso"].agg(lambda s: s.value_counts(normalize=True).iloc[0])
    return float((top > umbral).mean())


# ── De fragmentos a casos ──
def temas_por_caso(etiquetas, casos, min_frac=0.1, min_n=3):
    """Un caso pertenece a un tema si al menos min_n de sus fragmentos y min_frac de ellos (sin contar ruido) son
    de ese tema. Devuelve un DataFrame (caso_id, tema, n, frac), una fila por pertenencia."""
    d = pd.DataFrame({"tema": etiquetas, "caso_id": np.asarray(casos)})
    d = d[d.tema >= 0]
    n = d.groupby(["caso_id", "tema"]).size().rename("n").reset_index()
    n["frac"] = n["n"] / n.groupby("caso_id")["n"].transform("sum")
    return n[(n["n"] >= min_n) & (n["frac"] >= min_frac)].sort_values(["caso_id", "frac"], ascending=[True, False])


def tema_dominante(etiquetas, casos):
    """El tema con más fragmentos de cada caso (sin contar ruido). Serie indexada por caso_id."""
    d = pd.DataFrame({"tema": etiquetas, "caso_id": np.asarray(casos)})
    d = d[d.tema >= 0]
    return d.groupby("caso_id")["tema"].agg(lambda s: s.value_counts().index[0])


# ── Validación externa ──
def _matriz_pertenencia(membresia, casos):
    """Casos × temas (0/1) para los casos dados, y la lista de temas."""
    temas = sorted(membresia["tema"].unique())
    P = np.zeros((len(casos), len(temas)), dtype=int)
    pos = {c: i for i, c in enumerate(casos)}
    col = {t: j for j, t in enumerate(temas)}
    for c, t in zip(membresia["caso_id"], membresia["tema"]):
        if c in pos:
            P[pos[c], col[t]] = 1
    return P, temas


def _f1_temas(y, P):
    """F1 de cada tema (columna de P) frente a la etiqueta y, sin bucles."""
    tp = y @ P
    den = y.sum() + P.sum(0)
    return np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)


def alineacion(membresia, Y):
    """Para cada etiqueta externa (columna de Y, filas indexadas por caso_id), el tema que mejor la reproduce:
    F1 de «el caso pertenece al tema» frente a «el caso tiene la etiqueta». Se compara con marcar todos los casos
    como positivos (f1_base). Solo cuentan los casos de Y."""
    P, temas = _matriz_pertenencia(membresia, Y.index)
    filas = []
    for etiqueta in Y.columns:
        y = Y[etiqueta].to_numpy().astype(int)
        f1s = _f1_temas(y, P)
        j = int(np.argmax(f1s)) if len(temas) else 0
        p = y.mean()
        filas.append({"etiqueta": etiqueta, "positivos": int(y.sum()), "mejor_tema": temas[j] if temas else None,
                      "f1": float(f1s.max()) if len(temas) else 0.0, "f1_base": 2 * p / (1 + p)})
    return pd.DataFrame(filas)


def alineacion_nula(membresia, Y, n=1000, semilla=SEMILLA):
    """Prueba de permutación para alineacion(): baraja qué caso tiene cada etiqueta y vuelve a tomar el mejor de los
    temas. Así se mide cuánto F1 da elegir el mejor entre k temas sin ninguna relación real. Devuelve, por etiqueta,
    el F1 observado, la media y el percentil 95 del nulo, y el valor p (con la corrección +1)."""
    P, _ = _matriz_pertenencia(membresia, Y.index)
    rng = np.random.default_rng(semilla)
    filas = []
    for etiqueta in Y.columns:
        y = Y[etiqueta].to_numpy().astype(int)
        obs = _f1_temas(y, P).max()
        nulo = np.array([_f1_temas(rng.permutation(y), P).max() for _ in range(n)])
        filas.append({"etiqueta": etiqueta, "f1": obs, "f1_nulo_media": nulo.mean(),
                      "f1_nulo_p95": np.percentile(nulo, 95), "p_valor": (1 + (nulo >= obs).sum()) / (n + 1)})
    return pd.DataFrame(filas)


def etiquetas_articulos():
    """Artículos violados por caso (Tarea 1): DataFrame indexado por caso_id con columnas art_N (0/1)."""
    a = pd.read_parquet(DIR_DATOS / "articulos.parquet")
    return a.set_index("caso_id")[[c for c in a.columns if c.startswith("art_")]]


# Subtemas del conjunto C mal extraídos (ver CLAUDE.md, tropiezos): fuera de toda evaluación nueva.
C_EXCLUIDOS = {"C019", "C020", "C021", "C033", "C034"}


def etiquetas_cuadernillos():
    """Tema de los Cuadernillos de la Corte en el que se cita cada caso: DataFrame indexado por caso_id con una columna
    0/1 por tema (un caso puede estar en varios)."""
    raiz = Path(__file__).resolve().parent.parent / "evaluacion"
    cc = pd.read_csv(raiz / "consultas_cuadernillos.csv")
    cc = cc[~cc["consulta_id"].isin(C_EXCLUIDOS)]
    q = pd.read_csv(raiz / "qrels_cuadernillos.csv").merge(cc[["consulta_id", "tema"]], on="consulta_id")
    casos = pd.read_parquet(BASE_DIR / "procesado" / "corpus_limpio.parquet", columns=["doc_id", "caso_id"])
    q = q.merge(casos, on="doc_id")
    return pd.crosstab(q["caso_id"], q["tema"]).clip(upper=1)
