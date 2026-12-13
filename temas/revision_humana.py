"""Evaluación humana de los temas: prueba de intrusión de palabras (Chang et al., 2009) y calificación de los nombres
que propuso DeepSeek.

    python temas/revision_humana.py generar     # hojas en blanco en temas/revision/ y la clave en procesado/temas/
    python temas/revision_humana.py puntuar     # lee las hojas llenas y escribe t3_intrusion.csv y t3_nombres.csv

Intrusión: cada ítem son las 5 palabras más fuertes de un tema y 1 intrusa, barajadas. La intrusa está entre las 10
primeras de otro tema y en la mitad inferior de este. Si el tema es coherente, la intrusa salta a la vista. La
precisión del modelo es la fracción de evaluadores que la encuentran.

Cada integrante copia las hojas con sus iniciales (intrusion_ABC.csv, nombres_ABC.csv) y llena la columna vacía,
sin mirar la clave. DeepSeek llena intrusion_deepseek.csv aparte: se informa por separado y se compara con los humanos.
"""
import sys
import unicodedata
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from temas import DIR_TEMAS, SEMILLA

DIR_REV = Path(__file__).resolve().parent / "revision"
RUTA_CLAVE = DIR_TEMAS / "intrusion_clave.csv"


def items_intrusion(componentes, vocab, n_top=5, semilla=SEMILLA):
    """Un ítem por tema: (tema, palabras barajadas, intrusa)."""
    rng = np.random.default_rng(semilla)
    orden = np.argsort(-componentes, axis=1)
    k, v = componentes.shape
    items = []
    for t in range(k):
        bajas = set(orden[t, v // 2:])                       # mitad inferior de este tema
        cand = [j for o in range(k) if o != t for j in orden[o, :10] if j in bajas]
        intrusa = vocab[rng.choice(sorted(set(cand)))]
        palabras = [vocab[j] for j in orden[t, :n_top]] + [intrusa]
        items.append((t, list(rng.permutation(palabras)), intrusa))
    return items


def sin_tildes(texto):
    """Minúsculas y sin tildes: «busqueda» cuenta igual que «búsqueda» al puntuar."""
    return "".join(c for c in unicodedata.normalize("NFD", str(texto).strip().lower()) if unicodedata.category(c) != "Mn")


def fleiss_kappa(conteos):
    """conteos: ítems × categorías, cuántos evaluadores eligieron cada categoría (mismo número por ítem)."""
    c = np.asarray(conteos, dtype=float)
    n = c.sum(1)[0]
    p_j = c.sum(0) / c.sum()
    p_i = ((c ** 2).sum(1) - n) / (n * (n - 1))
    pe = (p_j ** 2).sum()
    return (p_i.mean() - pe) / (1 - pe) if pe < 1 else 1.0


def generar():
    m = joblib.load(DIR_TEMAS / "modelo_nmf.joblib")
    items = items_intrusion(m["nmf"].components_, m["vocab"])
    orden = np.random.default_rng(SEMILLA).permutation(len(items))   # el número de ítem no delata el tema
    hoja = pd.DataFrame({"item": range(1, len(items) + 1),
                         "palabras": [", ".join(items[i][1]) for i in orden], "intrusa": ""})
    clave = pd.DataFrame({"item": range(1, len(items) + 1), "tema": [items[i][0] for i in orden],
                          "intrusa": [items[i][2] for i in orden]})
    hoja.to_csv(DIR_REV / "intrusion_hoja.csv", index=False, encoding="utf-8")
    clave.to_csv(RUTA_CLAVE, index=False, encoding="utf-8")
    nombres = pd.read_csv(Path(__file__).resolve().parent / "nombres_temas.csv", encoding="utf-8")
    claves = pd.read_csv(DIR_TEMAS.parent / "clasificacion/resultados/t3_palabras_clave.csv", encoding="utf-8")
    hoja_n = nombres[["tema", "nombre"]].merge(claves[["tema", "palabras_clave"]], on="tema")
    hoja_n["calificacion"] = ""                  # 2 = adecuado, 1 = parcial, 0 = no describe el tema
    hoja_n.to_csv(DIR_REV / "nombres_hoja.csv", index=False, encoding="utf-8")
    print(f"{len(hoja)} ítems en {DIR_REV / 'intrusion_hoja.csv'}; clave en {RUTA_CLAVE}")


def puntuar():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "clasificacion"))
    from comun import guardar_tabla
    clave = pd.read_csv(RUTA_CLAVE, encoding="utf-8")
    hojas = {p.stem.split("_", 1)[1]: pd.read_csv(p, encoding="utf-8") for p in sorted(DIR_REV.glob("intrusion_*.csv"))
             if p.stem != "intrusion_hoja"}
    humanos = [k for k in hojas if k != "deepseek"]
    assert humanos, "no hay hojas llenas (intrusion_<iniciales>.csv)"
    r = clave.copy()
    for k, h in hojas.items():
        r[k] = h.set_index("item")["intrusa"].map(sin_tildes).reindex(r["item"]).to_numpy() == r["intrusa"].map(sin_tildes)
    r["precision_humanos"] = r[humanos].mean(axis=1)
    # Kappa de Fleiss sobre la palabra elegida (posición en la lista), entre humanos
    pos = {}
    hoja = pd.read_csv(DIR_REV / "intrusion_hoja.csv", encoding="utf-8").set_index("item")
    for k in humanos:
        el = hojas[k].set_index("item")["intrusa"].map(sin_tildes)
        lista = {i: [sin_tildes(w) for w in hoja.loc[i, "palabras"].split(", ")] for i in r["item"]}
        pos[k] = [lista[i].index(el[i]) if el[i] in lista[i] else 6 for i in r["item"]]
    conteos = np.zeros((len(r), 7))
    for k in humanos:
        conteos[np.arange(len(r)), pos[k]] += 1
    fila = {"evaluadores": len(humanos), "precision_media": r["precision_humanos"].mean(),
            "kappa_fleiss": fleiss_kappa(conteos) if len(humanos) > 1 else np.nan}
    if "deepseek" in hojas:
        fila["precision_deepseek"] = r["deepseek"].mean()
        fila["acuerdo_deepseek_mayoria"] = float(((r["precision_humanos"] > 0.5) == r["deepseek"]).mean())
    guardar_tabla(r.sort_values("tema").set_index("tema").round(4), "t3_intrusion_por_tema")
    print(guardar_tabla(pd.DataFrame([fila]).round(4), "t3_intrusion").to_string())

    nombres = [pd.read_csv(p, encoding="utf-8").set_index("tema")["calificacion"].rename(p.stem.split("_", 1)[1])
               for p in sorted(DIR_REV.glob("nombres_*.csv")) if p.stem != "nombres_hoja"]
    if nombres:
        n = pd.concat(nombres, axis=1)
        n["media"] = n.mean(axis=1)
        guardar_tabla(n.round(3), "t3_nombres")
        print(f"Nombres: calificación media {n['media'].mean():.2f} de 2; adecuados por mayoría "
              f"{(n.drop(columns='media').ge(2).mean(axis=1) > 0.5).sum()} de {len(n)}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"generar": generar, "puntuar": puntuar}[sys.argv[1]]()
