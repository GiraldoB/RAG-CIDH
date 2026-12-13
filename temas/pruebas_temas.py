"""Pruebas de temas.py con datos sintéticos (sin GPU ni datos del proyecto). Uso: python temas/pruebas_temas.py"""
import sys

import numpy as np
import pandas as pd

from temas import (alineacion, asignar_por_centroide, centroides, ctfidf, diversidad, dominancia_caso, matriz_conteos,
                   nombres_propios, npmi, palabras_clave, tema_dominante, temas_por_caso, vocabulario)

sys.stdout.reconfigure(encoding="utf-8")
N = 0


def check(cond, msg):
    global N
    assert cond, msg
    N += 1


# Vocabulario: un término entra si aparece en suficientes casos y no en casi todos
textos = ["tortura detención celda", "tortura celda juan", "desaparición fosa", "desaparición fosa pedro",
          "corte tortura", "corte desaparición art_8_1"]
casos = ["c1", "c1", "c2", "c2", "c3", "c4"]
v = list(vocabulario(textos, casos, min_casos=2, max_frac=0.6))
check("tortura" in v and "desaparición" in v, "términos de 2 casos entran")
check("juan" not in v and "pedro" not in v, "nombres de un solo caso no entran")
check("corte" in v, "corte está en 2 de 4 casos (50 %), entra")
check(not any(w.startswith("art") for w in v), "las citas de artículos no son términos")
v = list(vocabulario(textos, casos, min_casos=1, max_frac=0.4))
check("corte" not in v and "juan" in v, "max_frac saca lo que está en demasiados casos")

v = list(vocabulario(textos, casos, min_casos=2, max_frac=0.6, excluir={"tortura"}))
check("tortura" not in v and "desaparición" in v, "excluir saca términos del vocabulario")

# Nombres propios: mayúscula inicial fuera del inicio de la oración
np_ = nombres_propios(["La víctima José fue detenida. Luego José declaró en Lima ante la Corte.",
                       "José y la Corte. Detenida en Lima, la víctima habló."], umbral=0.9, min_apariciones=2)
check({"josé", "lima", "corte"} <= np_, f"nombres propios: {np_}")
check("víctima" not in np_ and "detenida" not in np_, "palabras comunes y las de inicio de oración no cuentan")

# c-TF-IDF y palabras clave
vocab = np.array(["tortura", "celda", "fosa", "desaparición"])
M = matriz_conteos(["tortura celda tortura", "celda tortura", "fosa desaparición", "desaparición fosa fosa"], vocab)
etiquetas = np.array([0, 0, 1, -1])
temas, W = ctfidf(M, etiquetas)
check(temas == [0, 1], "el ruido (-1) no es tema")
pals = palabras_clave(W, vocab, n=2)
check(set(pals[0]) == {"tortura", "celda"} and set(pals[1]) == {"fosa", "desaparición"}, f"palabras clave: {pals}")
check(diversidad(pals) == 1.0 and diversidad([["a", "b"], ["a", "c"]]) == 0.75, "diversidad")

# NPMI: palabras que siempre van juntas dan 1, palabras que nunca coinciden dan -1
B = matriz_conteos(["tortura celda", "tortura celda", "fosa desaparición", "fosa desaparición"], vocab)
r = npmi([["tortura", "celda"], ["tortura", "fosa"]], B, vocab)
check(abs(r[0] - 1) < 1e-9 and r[1] == -1, f"npmi: {r}")

# Dominancia de un caso
check(dominancia_caso(np.array([0, 0, 0, 1, 1, -1]), ["a", "a", "b", "a", "b", "c"]) == 0.5,
      "tema 0: 2/3 de un caso; tema 1: mitad y mitad")

# Pertenencia de casos a temas
etq = np.array([0, 0, 0, 1, -1, 1, 1, 1, 0])
cas = ["a", "a", "a", "a", "a", "b", "b", "b", "b"]
m = temas_por_caso(etq, cas, min_frac=0.3, min_n=1)
check(set(map(tuple, m[["caso_id", "tema"]].values)) == {("a", 0), ("b", 1)}, f"pertenencia: {m}")
check(m.set_index(["caso_id", "tema"]).loc[("a", 0), "frac"] == 0.75, "el ruido no cuenta en la fracción")
check(tema_dominante(etq, cas).to_dict() == {"a": 0, "b": 1}, "tema dominante")

# Centroides y asignación
X = np.array([[1, 0], [0.9, 0.1], [0, 1], [0.1, 0.9], [0.8, 0.2]], dtype=float)
t, C = centroides(X, np.array([0, 0, 1, 1, -1]))
check(list(asignar_por_centroide(X[[4]], t, C)) == [0], "el ruido va al tema más cercano")
check(np.allclose(np.linalg.norm(C, axis=1), 1), "centroides normalizados")

# Alineación con etiquetas externas
memb = pd.DataFrame({"caso_id": ["a", "b", "c"], "tema": [0, 0, 1]})
Y = pd.DataFrame({"art_5": [1, 1, 0], "art_8": [0, 0, 1], "art_9": [1, 0, 1]}, index=["a", "b", "c"])
al = alineacion(memb, Y).set_index("etiqueta")
check(al.loc["art_5", "f1"] == 1 and al.loc["art_5", "mejor_tema"] == 0, "art_5 coincide con el tema 0")
check(al.loc["art_8", "f1"] == 1 and al.loc["art_8", "mejor_tema"] == 1, "art_8 coincide con el tema 1")
check(abs(al.loc["art_9", "f1_base"] - 2 * (2 / 3) / (1 + 2 / 3)) < 1e-9, "f1 base: marcar todos positivos")

# Fichas para nombrar los temas
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

from temas import escribir_fichas  # noqa: E402

d = pd.DataFrame({"caso_id": ["a", "a", "b", "b", "c"], "anio": [2000, 2001, None, 2003, 2004],
                  "seccion_canonica": ["Hechos"] * 5, "texto": ["uno", "dos", "tres", "cuatro", "cinco"]})
with tempfile.TemporaryDirectory() as tmp:
    escribir_fichas(d, X, np.array([0, 0, 1, 1, -1]), [["x"], ["y"]], tmp, n_fragmentos=1)
    fichas = sorted(p.name for p in Path(tmp).iterdir())
    check(fichas == ["tema_000.md", "tema_001.md"], f"una ficha por tema, sin ruido: {fichas}")
    f0 = (Path(tmp) / "tema_000.md").read_text(encoding="utf-8")
    check("> (a, 2000, Hechos) uno" in f0 and "dos" not in f0, "el fragmento más cercano al centro")
    check("s. f." in (Path(tmp) / "tema_001.md").read_text(encoding="utf-8") or "2003" in
          (Path(tmp) / "tema_001.md").read_text(encoding="utf-8"), "año ausente no rompe la ficha")

# Exploración por tema (explorar.py), con tablas sintéticas
from explorar import casos_por_tema, ficha_casos, listar_temas, pesos_tema, tema_de_texto  # noqa: E402
from temas import ajustar_nmf  # noqa: E402

corpus = pd.DataFrame({"caso_id": ["a", "a", "b", "c"], "titulo": ["caso a vs. perú", "caso a (interp.)",
                       "caso b vs. chile", "caso c vs. perú"], "estado": ["perú", "perú", "chile", "perú"],
                       "anio": [2001, 2003, 2010, 2015]})
fichas_ = ficha_casos(corpus)
check(fichas_.loc["a", "anio"] == 2001 and fichas_.loc["a", "titulo"] == "caso a vs. perú", "la primera sentencia da la ficha")
ct = pd.DataFrame({"caso_id": ["a", "b", "c", "a"], "tema": [0, 0, 0, 1], "n": [5, 9, 3, 4],
                   "frac": [0.5, 0.9, 0.3, 0.4]})
r = casos_por_tema(0, casos_temas=ct, fichas=fichas_)
check(list(r.caso_id) == ["b", "a", "c"] and r.titulo[0] == "Caso b vs. chile", f"orden por frac y mayúscula: {r}")
check(list(casos_por_tema(0, estado="Perú", desde=2010, casos_temas=ct, fichas=fichas_).caso_id) == ["c"],
      "filtros de Estado y año")
nom = pd.DataFrame({"tema": [0, 1], "nombre": ["x", "y"], "mostrar": [True, False]})
lt = listar_temas(nombres=nom, casos_temas=ct)
check(list(lt.tema) == [0] and lt.casos[0] == 3 and len(listar_temas(True, nom, ct)) == 2, "listar_temas oculta los no mostrados")

vocab_ = np.array(["tortura", "celda", "fosa", "desaparición"])
docs = ["tortura celda"] * 5 + ["fosa desaparición"] * 5
_, _, _, (tf_, nmf_) = ajustar_nmf(matriz_conteos(docs, vocab_), 2, 42)
mod = {"vocab": vocab_, "tfidf": tf_, "nmf": nmf_}
t1, t2 = tema_de_texto("tortura celda", modelo=mod), tema_de_texto("fosa", modelo=mod)
check(t1 is not None and t2 is not None and t1 != t2, "temas distintos para textos distintos")
check(tema_de_texto("hola mundo", modelo=mod) is None, "sin términos del vocabulario no hay tema")
check(np.allclose(pesos_tema(["tortura fosa"], mod).sum(), 1), "los pesos suman 1")

# Evaluación del filtro (evaluar_filtro.py)
from evaluar_filtro import ic_bootstrap, ndcg_recall, oraculo, top_k  # noqa: E402

s_ = np.array([0.9, 0.8, 0.7, 0.1])
check(list(top_k(s_, k=2)) == [0, 1] and list(top_k(s_, np.array([0, 1, 1, 0], bool), k=2)) == [1, 2], "top_k con máscara")
nd, rc = ndcg_recall([0, 1], {0: 2, 1: 1}, k=2)
check(nd == 1 and rc == 1, "orden ideal: nDCG 1")
check(ndcg_recall([1, 0], {0: 2, 1: 1}, k=2)[0] < 1 and ndcg_recall([3], {2: 1}, k=1) == (0, 0), "orden peor y sin aciertos")
masc = {0: np.array([1, 1, 0, 0], bool), 1: np.array([0, 0, 1, 1], bool)}
check(oraculo(s_, {2: 1}, masc) == 1, "el oráculo elige el tema que contiene al relevante")
m_, lo, hi = ic_bootstrap(np.array([0.1, 0.2, 0.3]))
check(abs(m_ - 0.2) < 1e-9 and lo <= m_ <= hi, "intervalo bootstrap alrededor de la media")

# Prueba de intrusión (revision_humana.py)
from revision_humana import fleiss_kappa, items_intrusion, sin_tildes  # noqa: E402

comp = np.array([[5, 4, 3, 0.1, 0.1, 0.1], [0.1, 0.1, 0.1, 5, 4, 3]])
voc = np.array(["a", "b", "c", "d", "e", "f"])
its = items_intrusion(comp, voc, n_top=2)
check(its[0][2] in {"d", "e", "f"} and its[1][2] in {"a", "b", "c"}, f"la intrusa viene del otro tema: {its}")
check(set(its[0][1]) == {"a", "b", its[0][2]}, "5 mejores (aquí 2) más la intrusa")
check(abs(fleiss_kappa([[3, 0], [0, 3], [3, 0]]) - 1) < 1e-9, "acuerdo total: kappa 1")
check(fleiss_kappa([[2, 1], [1, 2], [2, 1], [1, 2]]) < 0, "acuerdo peor que el azar: kappa negativo")
check(sin_tildes(" Búsqueda ") == sin_tildes("busqueda") == "busqueda", "la intrusa se compara sin tildes ni mayúsculas")

# Prueba de permutación de la alineación
from temas import alineacion_nula  # noqa: E402

casos_ = [f"c{i}" for i in range(40)]
memb_ = pd.DataFrame({"caso_id": casos_, "tema": [0] * 20 + [1] * 20})
Y_ = pd.DataFrame({"real": [1] * 20 + [0] * 20, "azar": [1, 0] * 20}, index=casos_)
nul = alineacion_nula(memb_, Y_, n=200).set_index("etiqueta")
check(nul.loc["real", "f1"] == 1 and nul.loc["real", "p_valor"] < 0.01, f"asociación real: p pequeño {nul}")
check(nul.loc["azar", "p_valor"] > 0.2 and nul.loc["azar", "f1_nulo_media"] > 0.4,
      "sin asociación: p grande, y el mejor de 2 temas ya da F1 alto por azar")

print(f"OK: {N} comprobaciones")
