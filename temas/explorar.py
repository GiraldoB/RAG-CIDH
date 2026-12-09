"""Exploración por tema, sin escribir una consulta, y tema de un texto nuevo. Es lo que usa el buscador.

    import sys; sys.path.append("temas")
    from explorar import listar_temas, casos_por_tema, tema_de_texto
    listar_temas()                                   # los temas que se ofrecen, con nombre y número de casos
    casos_por_tema(2, estado="colombia", desde=2005) # casos de «Desaparición forzada» en Colombia desde 2005
    tema_de_texto("desaparición de un estudiante")   # tema más probable de una consulta (o None)

Necesita procesado/temas/ (de ajustar_final.py) y temas/nombres_temas.csv (nombres revisados).
"""
import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from temas import BASE_DIR, DIR_TEMAS, matriz_conteos

RUTA_NOMBRES = Path(__file__).resolve().parent / "nombres_temas.csv"


@lru_cache(maxsize=1)
def _datos():
    nombres = pd.read_csv(RUTA_NOMBRES, encoding="utf-8")
    casos_temas = pd.read_parquet(DIR_TEMAS / "casos_temas.parquet")
    corpus = pd.read_parquet(BASE_DIR / "procesado" / "corpus_limpio.parquet",
                             columns=["caso_id", "titulo", "estado", "anio"])
    return nombres, casos_temas, ficha_casos(corpus)


def ficha_casos(corpus):
    """Una fila por caso: título de su primera sentencia, Estado y año de esa sentencia."""
    c = corpus.sort_values(["caso_id", "anio"], na_position="last").drop_duplicates("caso_id")
    return c.set_index("caso_id")[["titulo", "estado", "anio"]]


def mayuscula_inicial(s):
    return s[:1].upper() + s[1:] if isinstance(s, str) else s


def listar_temas(todos=False, nombres=None, casos_temas=None):
    """Temas con nombre, tipo, número de casos y de fragmentos. Por defecto, solo los que se ofrecen (mostrar)."""
    if nombres is None:
        nombres, casos_temas, _ = _datos()
    n = casos_temas.groupby("tema").agg(casos=("caso_id", "nunique"), fragmentos=("n", "sum"))
    t = nombres.join(n, on="tema").fillna({"casos": 0, "fragmentos": 0})
    t[["casos", "fragmentos"]] = t[["casos", "fragmentos"]].astype(int)
    return (t if todos else t[t["mostrar"]]).sort_values("casos", ascending=False).reset_index(drop=True)


def casos_por_tema(tema, estado=None, desde=None, hasta=None, casos_temas=None, fichas=None):
    """Casos de un tema, del más centrado en el tema al menos (frac: parte de sus fragmentos de Hechos y Fondo
    que son del tema). Filtros opcionales por Estado (en minúsculas, como en los datos) y por año."""
    if casos_temas is None:
        _, casos_temas, fichas = _datos()
    c = casos_temas[casos_temas["tema"] == tema].join(fichas, on="caso_id")
    if estado is not None:
        c = c[c["estado"] == estado.lower()]
    if desde is not None:
        c = c[c["anio"] >= desde]
    if hasta is not None:
        c = c[c["anio"] <= hasta]
    c = c.assign(titulo=c["titulo"].map(mayuscula_inicial), estado=c["estado"].map(mayuscula_inicial))
    return c.sort_values(["frac", "n"], ascending=False)[["caso_id", "titulo", "estado", "anio", "n", "frac"]] \
        .reset_index(drop=True)


@lru_cache(maxsize=1)
def _modelo():
    return joblib.load(DIR_TEMAS / "modelo_nmf.joblib")


def pesos_tema(textos_normalizados, modelo=None):
    """Proporción de cada tema en cada texto ya normalizado (lemas, como texto_normalizado). Filas sin ningún
    término del vocabulario quedan en cero."""
    m = modelo or _modelo()
    W = m["nmf"].transform(m["tfidf"].transform(matriz_conteos(list(textos_normalizados), m["vocab"])))
    return W / np.maximum(W.sum(1, keepdims=True), 1e-12)


def tema_de_texto(texto_normalizado, min_peso=0.3, modelo=None):
    """Tema dominante de un texto normalizado, o None si ningún tema llega a min_peso (texto sin tema claro)."""
    w = pesos_tema([texto_normalizado], modelo)[0]
    return int(w.argmax()) if w.max() >= min_peso else None


def cargar_normalizar(ruta_notebook=None):
    """Trae normalizar() del notebook de la Entrega 1 (lematización con spaCy), sin ejecutar el resto: las consultas
    deben pasar por la misma normalización que los fragmentos. Mismo mecanismo que pruebas_notebook.py."""
    import ast

    import spacy
    ruta = ruta_notebook or Path(__file__).resolve().parent.parent / "proyecto_corregido.ipynb"
    nb = json.load(open(ruta, encoding="utf-8"))
    G = {}
    for marca in ["import os, json, re, unicodedata, warnings", '"modelo_spacy":', "NEGACIONES = {",
                  "def filtrar_tokens(doc):"]:
        (src,) = ["".join(c["source"]) for c in nb["cells"] if marca in "".join(c["source"])]
        arbol = ast.parse("".join(l for l in src.splitlines(keepends=True) if not l.lstrip().startswith(("%", "!"))))
        for nodo in arbol.body:
            es_const = isinstance(nodo, ast.Assign) and all(isinstance(t, ast.Name) and t.id.isupper()
                                                             for t in nodo.targets)
            if isinstance(nodo, (ast.Import, ast.ImportFrom, ast.FunctionDef)) or es_const:
                try:
                    exec(compile(ast.Module([nodo], []), "nb", "exec"), G)
                except ImportError:
                    pass
    G["nlp"] = spacy.load(G["CONFIG"]["modelo_spacy"], disable=["parser", "ner"])
    return G["normalizar"]
