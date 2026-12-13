"""Recuperador: usa buscar() de la Entrega 1 fuera del notebook, sin copiar su código.

Las funciones se ejecutan desde las celdas del notebook (por marcador, como en pruebas_notebook.py) dentro de un
espacio de nombres propio; aquí solo se cargan los artefactos y las variables globales que esas celdas esperan.
"""
import ast
import json
import re
from functools import cached_property

import numpy as np
import pandas as pd

from . import secciones

# Celdas del notebook que hay que ejecutar, por su marcador (como en pruebas_notebook.py)
MARCAS = ["NEGACIONES = {", "def filtrar_tokens(doc):", "def ranking_lexico(", "def buscar(consulta"]
MODELO_EMBEDDING = "intfloat/multilingual-e5-base"     # celda de SentenceTransformer( del notebook
UMBRAL_CASI_DUPLICADO = 0.97                            # celda de UMBRAL_CASI_DUPLICADO = del notebook


def celda(nb, marca):
    (s,) = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code" and marca in "".join(c["source"])]
    return s


def cargar(nb, marca, ns):
    """Ejecuta en ns los imports, las funciones y las constantes en MAYÚSCULAS de la celda; el resto se ignora."""
    arbol = ast.parse("".join(l for l in celda(nb, marca).splitlines(keepends=True) if not l.lstrip().startswith(("%", "!"))))
    for nodo in arbol.body:
        es_const = isinstance(nodo, ast.Assign) and all(isinstance(t, ast.Name) and t.id.isupper() for t in nodo.targets)
        if isinstance(nodo, (ast.Import, ast.ImportFrom)):
            try:
                exec(compile(ast.Module([nodo], []), "nb", "exec"), ns)
            except ImportError:
                pass
        elif isinstance(nodo, ast.FunctionDef) or es_const:
            exec(compile(ast.Module([nodo], []), "nb", "exec"), ns)


def con_filtro_tema(mascara_filtros, casos_chunks, membresia):
    """mascara_filtros del notebook con un filtro más, `tema`: deja solo los chunks de los casos de ese tema.

    Los temas son los del modelo no supervisado (NMF, temas/): membresia es procesado/temas/casos_temas.parquet
    (caso_id, tema). buscar() llama a mascara_filtros por su nombre global, así que basta con sustituirla en ns.
    """
    def mascara(tema=None, **filtros):
        m = mascara_filtros(**filtros)
        if tema is not None:
            if membresia is None:
                raise ValueError("No hay temas: falta procesado/temas/casos_temas.parquet (temas/ajustar_final.py)")
            m &= np.isin(casos_chunks, membresia.loc[membresia["tema"].eq(int(tema)), "caso_id"].to_numpy())
        return m
    return mascara


class Recuperador:
    """Carga los artefactos de procesado/caracteristicas una vez y expone la búsqueda híbrida.

    El filtro `seccion` usa `seccion_rag` (7 clases o «Sin clasificar»), no la sección del notebook (secciones.aplicar).
    """

    def __init__(self, config):
        import faiss
        import spacy
        import torch
        from rank_bm25 import BM25Okapi
        from sentence_transformers import SentenceTransformer
        from spacy.lang.es.stop_words import STOP_WORDS
        from tqdm.auto import tqdm

        self.config = config
        c = config.caracteristicas
        df = secciones.aplicar(pd.read_parquet(c / "chunks.parquet"), config)
        cfg = json.loads((config.base / "procesado" / "config_preprocesamiento.json").read_text(encoding="utf-8"))
        nlp = spacy.load(cfg["modelo_spacy"], disable=["parser", "ner"])
        disp = "cuda" if torch.cuda.is_available() else "cpu"
        modelo = SentenceTransformer(MODELO_EMBEDDING, device=disp)
        if disp == "cuda":
            modelo = modelo.half()
        modelo.max_seq_length = 512
        self.ns = {"np": np, "re": re, "faiss": faiss, "tqdm": tqdm, "STOP_ES": STOP_WORDS, "CONFIG": cfg, "nlp": nlp,
                   "UMBRAL_CASI_DUPLICADO": UMBRAL_CASI_DUPLICADO, "df_chunks": df, "embedding_model": modelo,
                   "embeddings": np.load(c / "embeddings.npy"), "faiss_index": faiss.read_index(str(c / "indice.faiss")),
                   "bm25": BM25Okapi(df["texto_normalizado"].str.split().tolist(), k1=1.5, b=0.75)}  # k1 y b de la celda de BM25
        nb = json.loads((config.base / config.notebook).read_text(encoding="utf-8"))
        for m in MARCAS:
            cargar(nb, m, self.ns)
        ruta = config.base / "procesado" / "temas" / "casos_temas.parquet"
        membresia = pd.read_parquet(ruta) if ruta.exists() else None
        self.ns["mascara_filtros"] = con_filtro_tema(self.ns["mascara_filtros"], df["caso_id"].to_numpy(), membresia)

    @property
    def chunks(self):
        return self.ns["df_chunks"]

    @cached_property
    def parrafos(self):
        """parrafos.parquet con lo que necesita sistema.contexto.expandir; se lee en la primera pregunta."""
        return pd.read_parquet(self.config.base / "procesado" / "parrafos.parquet",
                               columns=["doc_id", "orden", "parte", "num_parrafo", "texto"])

    @cached_property
    def corpus(self):
        """doc_id y fecha de corpus_limpio.parquet, para las citas."""
        return pd.read_parquet(self.config.base / "procesado" / "corpus_limpio.parquet", columns=["doc_id", "fecha"])

    def candidatos(self, consulta, n=40, **filtros):
        """n chunks del híbrido sin diversificar (DataFrame), con la columna `coseno` de cada uno con la consulta.

        filtros: estado, anio_min, anio_max, tipo_sentencia, articulo, seccion (los de mascara_filtros del notebook)
        y tema (con_filtro_tema).
        """
        res = self.ns["buscar"](consulta, "hibrido", k=n, diversificado=False, **filtros)
        q = self.ns["embedding_model"].encode([f"query: {consulta}"], normalize_embeddings=True, convert_to_numpy=True)
        res["coseno"] = self.ns["embeddings"][res.index.to_numpy()] @ q[0].astype(np.float32)
        return res

    def diversificar(self, candidatos, k, max_por_caso):
        """Los k primeros con a lo sumo max_por_caso por caso y sin casi duplicados (función del notebook)."""
        return candidatos.iloc[self.ns["diversificar"](candidatos.index.to_numpy(), k, max_por_caso)]
