"""Sección de cada chunk para el RAG: asigna `seccion_rag` a cada chunk y la usa en el filtro por sección.

Uso (con CORTEIDH_BASE en la carpeta del proyecto (por defecto, la de arriba de sistema/)):
    python -m sistema.secciones exportar   # textos de las secciones «Otras» sin clase, para DeepSeek
    python -m sistema.secciones exportar-fragmentos   # secciones mezcladas, fragmento por fragmento (segunda pasada)
    python -m sistema.secciones            # escribe procesado/rag/secciones_chunks.parquet

`seccion_rag` es una de las 7 clases de la Tarea 2 o «Sin clasificar». `origen`, de menor a mayor prioridad:
    título      seccion_t2(seccion_canonica, seccion) de clasificacion/comun.py
    referencia  chunks «Sin sección»: etiqueta de clasificacion/secciones_romanas.py (PDF, LLM revisado, correcciones)
    llm         chunks «Otras» que seccion_t2 no clasifica: respuesta de DeepSeek por sección
                (procesado/rag/secciones_otras/respuestas.jsonl; instrucciones en evaluacion/revision/)
    llm fragmento  secciones mezcladas (DeepSeek dio etiqueta secundaria o confianza baja): una etiqueta por
                fragmento (procesado/rag/secciones_otras/respuestas_fragmentos.jsonl)
    corrección  rag/secciones_otras_correcciones.csv (clave, etiqueta, motivo); la clave es un archivo de sección
                o un chunk_id, y la corrección de un chunk gana a la de su sección
Nunca se usa la predicción de la Tarea 2: en Hechos su precisión es 0,49.
"""
import json
import sys
from pathlib import Path

import pandas as pd

from .config import Config  # noqa: E402

# clasificacion/comun.py (contrato de la Entrega 2) está en la raíz del proyecto
_CLASIFICACION = Config().base.resolve() / "clasificacion"
if not (_CLASIFICACION / "comun.py").exists():
    raise ImportError(f"No encuentro {_CLASIFICACION / 'comun.py'}: fije CORTEIDH_BASE en la carpeta del proyecto (por defecto, la de arriba de sistema/)")
sys.path.append(str(_CLASIFICACION))
from comun import CLASES_SECCION, seccion_t2  # noqa: E402

SIN_CLASIFICAR = "Sin clasificar"
CORRECCIONES = Path(__file__).resolve().parent / "secciones_otras_correcciones.csv"
MAX_PALABRAS_LLM = 6000      # como en secciones_romanas.py: las secciones más largas se recortan por el centro
COLUMNAS = ["doc_id", "chunk_id", "titulo", "anio", "tipo_sentencia", "seccion", "seccion_canonica", "texto"]


def _rutas(config):
    d = config.base / "procesado" / "rag"
    return d / "secciones_otras", config.base / "procesado/clasificacion/secciones_romanas/chunks_etiquetados.csv"


def secciones_otras(ch):
    """Una fila por (doc_id, seccion) de los chunks «Otras» sin clase, con el nombre de su archivo de texto."""
    o = ch[ch["seccion_canonica"].eq("Otras") & ch.apply(lambda r: seccion_t2(r.seccion_canonica, r.seccion) is None,
                                                         axis=1)].sort_values("chunk_id")
    sec = o.groupby(["doc_id", "seccion"], sort=False).size().rename("n_chunks").reset_index()
    sec["archivo"] = sec["doc_id"] + "__" + sec.groupby("doc_id").cumcount().map("{:02d}".format) + ".md"
    return o, sec


def asignar(ch, referencia, llm, correcciones, llm_fragmentos=None):
    """S1 sin E/S. ch: chunks con chunk_id, seccion_canonica, seccion y archivo (vacío si no es «Otras» sin clase).
    referencia, llm_fragmentos: chunk_id -> etiqueta. llm: archivo -> etiqueta. correcciones: archivo o chunk_id -> etiqueta.
    Devuelve DataFrame chunk_id, seccion_rag, origen."""
    llm_fragmentos = pd.Series(dtype=object) if llm_fragmentos is None else llm_fragmentos
    t = pd.DataFrame({"chunk_id": ch["chunk_id"].to_numpy(), "seccion_rag": SIN_CLASIFICAR, "origen": "sin clasificar"})
    capas = [([seccion_t2(c, s) for c, s in zip(ch["seccion_canonica"], ch["seccion"])], "título"),
             (ch["chunk_id"].map(referencia).where(ch["seccion_canonica"].eq("Sin sección")), "referencia"),
             (ch["archivo"].map(llm), "llm"), (ch["chunk_id"].map(llm_fragmentos), "llm fragmento"),
             (ch["chunk_id"].map(correcciones).fillna(ch["archivo"].map(correcciones)), "corrección")]
    for valores, origen in capas:                       # de menor a mayor prioridad
        v = pd.Series(list(valores), dtype=object)
        hay = v.notna().to_numpy()
        assert v[hay].isin(CLASES_SECCION).all(), f"etiqueta no válida en el origen {origen}: {set(v[hay]) - set(CLASES_SECCION)}"
        t.loc[hay, "seccion_rag"], t.loc[hay, "origen"] = v[hay].to_numpy(), origen
    return t


def _leer_llm(ruta, clave="archivo", completo=False):
    """Respuestas válidas de DeepSeek: clave -> etiqueta (o el registro completo)."""
    llm = {}
    if ruta.exists():
        for linea in ruta.read_text(encoding="utf-8").splitlines():
            if linea.strip():
                j = json.loads(linea)
                if j.get("seccion") in CLASES_SECCION:
                    llm[j[clave]] = j if completo else j["seccion"]   # si se respondió dos veces, vale la última
                else:
                    print(f"{ruta.name}: etiqueta no válida {j.get('seccion')!r} en {j.get(clave)}; se ignora")
    return llm if completo else pd.Series(llm, dtype=object)


def construir(config=None):
    config = config or Config()
    dir_otras, ruta_ref = _rutas(config)
    ch = pd.read_parquet(config.caracteristicas / "chunks.parquet", columns=COLUMNAS)
    _, sec = secciones_otras(ch)
    ch = ch.merge(sec[["doc_id", "seccion", "archivo"]], on=["doc_id", "seccion"], how="left")
    ref = pd.read_csv(ruta_ref).set_index("chunk_id")["etiqueta"]
    t = asignar(ch, ref, _leer_llm(dir_otras / "respuestas.jsonl"), _leer_correcciones(),
                _leer_llm(dir_otras / "respuestas_fragmentos.jsonl", clave="chunk_id"))
    config.secciones.parent.mkdir(parents=True, exist_ok=True)
    t.to_parquet(config.secciones, index=False)
    print(pd.crosstab(t["seccion_rag"], t["origen"], margins=True).to_string())
    faltan = ch.loc[t["origen"].eq("sin clasificar").to_numpy(), "archivo"].nunique()
    if faltan:
        print(f"\n{faltan} secciones «Otras» sin respuesta del LLM: quedan como «{SIN_CLASIFICAR}».")
    return t


def _leer_correcciones():
    return pd.read_csv(CORRECCIONES).set_index("clave")["etiqueta"] if CORRECCIONES.exists() else pd.Series(dtype=object)


def mezcladas(respuestas, sec, correcciones):
    """Secciones de 2 o más fragmentos con etiqueta secundaria o confianza baja y sin corrección: van a la segunda pasada."""
    m = sec["archivo"].map(lambda a: bool(respuestas.get(a, {}).get("secundaria"))
                           or respuestas.get(a, {}).get("confianza") == "baja")
    return sec[m & sec["n_chunks"].ge(2) & ~sec["archivo"].isin(correcciones.index)]


def exportar_fragmentos(config=None):
    """Escribe procesado/rag/secciones_otras/fragmentos/*.md: cada sección mezclada con sus fragmentos numerados."""
    config = config or Config()
    dir_otras, _ = _rutas(config)
    o, sec = secciones_otras(pd.read_parquet(config.caracteristicas / "chunks.parquet", columns=COLUMNAS))
    resp = _leer_llm(dir_otras / "respuestas.jsonl", completo=True)
    mix = mezcladas(resp, sec, _leer_correcciones())
    dest = dir_otras / "fragmentos"
    dest.mkdir(parents=True, exist_ok=True)
    for f in dest.glob("*.md"):
        f.unlink()
    for s in mix.itertuples():
        g = o[o["doc_id"].eq(s.doc_id) & o["seccion"].eq(s.seccion)]
        m = g.iloc[0]
        anio = int(m.anio) if pd.notna(m.anio) else "s.f."
        partes = [f"# {m.titulo} ({anio}) · sentencia de {m.tipo_sentencia} · título de la sección: «{s.seccion}»",
                  f"Etiqueta de la sección completa en la primera pasada: {resp[s.archivo]['seccion']} "
                  f"(secundaria: {resp[s.archivo].get('secundaria')}). {len(g)} fragmentos, en orden."]
        partes += [f"### {c.chunk_id}\n{c.texto}" for c in g.itertuples()]
        (dest / s.archivo).write_text("\n\n".join(partes) + "\n", encoding="utf-8")
    print(f"{len(mix)} secciones mezcladas ({mix['n_chunks'].sum()} fragmentos) en {dest}")


def exportar(config=None):
    """Escribe procesado/rag/secciones_otras/textos/*.md y secciones.csv para que DeepSeek clasifique cada sección."""
    config = config or Config()
    dir_otras, _ = _rutas(config)
    o, sec = secciones_otras(pd.read_parquet(config.caracteristicas / "chunks.parquet", columns=COLUMNAS))
    (dir_otras / "textos").mkdir(parents=True, exist_ok=True)
    for f in (dir_otras / "textos").glob("*.md"):
        f.unlink()
    for (doc_id, seccion), g in o.groupby(["doc_id", "seccion"], sort=False):
        archivo = sec.loc[sec["doc_id"].eq(doc_id) & sec["seccion"].eq(seccion), "archivo"].iat[0]
        pal = " ".join(g["texto"]).split()
        texto = " ".join(pal)
        if len(pal) > MAX_PALABRAS_LLM:
            mitad = MAX_PALABRAS_LLM // 2
            texto = " ".join(pal[:mitad]) + "\n\n[… se omite la parte central …]\n\n" + " ".join(pal[-mitad:])
        m = g.iloc[0]
        anio = int(m.anio) if pd.notna(m.anio) else "s.f."
        (dir_otras / "textos" / archivo).write_text(
            f"# {m.titulo} ({anio}) · sentencia de {m.tipo_sentencia} · título de la sección: «{seccion}»\n\n{texto}\n",
            encoding="utf-8")
    sec.to_csv(dir_otras / "secciones.csv", index=False, encoding="utf-8-sig")
    print(f"{len(sec)} secciones ({sec['n_chunks'].sum()} chunks) en {dir_otras / 'textos'}")


def aplicar(chunks, config=None):
    """S2: añade `seccion_rag` a df_chunks y la copia en `seccion_canonica`, que es la columna que filtra
    mascara_filtros(seccion=...) del notebook. La sección del notebook queda en `seccion_notebook`. Modifica `chunks`."""
    config = config or Config()
    t = pd.read_parquet(config.secciones).set_index("chunk_id")["seccion_rag"]
    chunks["seccion_rag"] = chunks["chunk_id"].map(t)
    assert chunks["seccion_rag"].notna().all(), "faltan chunks en secciones_chunks.parquet: vuelva a correr sistema.secciones"
    chunks["seccion_notebook"] = chunks["seccion_canonica"]
    chunks["seccion_canonica"] = chunks["seccion_rag"]
    return chunks


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"exportar": exportar, "exportar-fragmentos": exportar_fragmentos}.get(" ".join(sys.argv[1:]), construir)()
