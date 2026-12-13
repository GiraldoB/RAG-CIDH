"""Constructor de contexto: de candidatos recuperados al bloque de fragmentos del prompt.

Cada chunk se expande a sus párrafos numerados (parrafos.parquet); el LLM cita por párrafo, no por rango.
"""
import pandas as pd

from .citas import titulo_cita
from .tipos import Fragmento

TOKENS_POR_PALABRA = 1.6   # medido con el tokenizador de e5 (CAMBIOS.md §8.1); aproximación para cualquier LLM


def tokens_aprox(texto):
    return int(len(texto.split()) * TOKENS_POR_PALABRA)


def formatear_fragmento(fr):
    """Un fragmento como lo ve el LLM: cabecera con la etiqueta y cada párrafo con su número."""
    tipo = f"sentencia de {fr.tipo_sentencia}" if fr.tipo_sentencia else "sentencia"
    seccion = fr.seccion_rag or fr.seccion
    if fr.seccion_rag and fr.seccion not in ("", "Sin sección"):
        seccion += f" ({fr.seccion})"            # la clase y, si existe, el título del PDF
    cabecera = f"[F{fr.f}] {titulo_cita(fr.titulo)} · {tipo}, {fr.anio or 's.f.'} · sección: {seccion}"
    rotulo = "punto" if fr.parte == "resolutivos" else "párr."
    return "\n".join([cabecera] + [f"[{rotulo} {n}] {t}" if n is not None else t for n, t in fr.parrafos])


def formatear_contexto(fragmentos):
    return "\n\n".join(formatear_fragmento(fr) for fr in fragmentos)


def _num(x):
    return None if pd.isna(x) else int(x)


def _txt(x):
    return x if isinstance(x, str) and x else None     # NaN o vacío -> None


def expandir(chunk, parrafos):
    """(número, texto) de los párrafos del chunk. Un trozo de párrafo largo o un chunk sin número se queda como está."""
    ini, fin = _num(chunk["parr_ini"]), _num(chunk["parr_fin"])
    if ini is None or chunk["tipo_chunk"] == "parrafo_largo":
        return [(ini, chunk["texto"])]
    p = parrafos[(parrafos["doc_id"] == chunk["doc_id"]) & (parrafos["parte"] == chunk["parte"])].sort_values("orden")
    # Las líneas sin número (subtítulos, incisos) van con el párrafo numerado que las sigue, como en el chunk
    p = p[p["num_parrafo"].bfill().between(ini, fin)]
    return [(_num(n), t) for n, t in zip(p["num_parrafo"], p["texto"])] or [(ini, chunk["texto"])]


def fragmento(chunk, parrafos, fechas, f=0):
    """Fragmento de un chunk (fila de chunks.parquet). fechas: doc_id -> fecha de corpus_limpio.parquet."""
    return Fragmento(f, chunk["doc_id"], chunk["chunk_id"], _txt(chunk["titulo"]) or "", fechas.get(chunk["doc_id"]),
                     _num(chunk["anio"]), _txt(chunk["tipo_sentencia"]), chunk["seccion"], chunk["parte"],
                     expandir(chunk, parrafos), _txt(chunk.get("seccion_rag")) or "")


def construir_contexto(candidatos, parrafos, corpus, k=8, max_por_caso=2, max_tokens=5000, diversificar=None):
    """Diversificar, expandir cada chunk a sus párrafos numerados, recortar al presupuesto y ordenar por año.

    candidatos: DataFrame del recuperador (filas de chunks.parquet, en orden de relevancia), con `seccion_rag`
        (sistema.secciones.aplicar): va a Fragmento.seccion_rag.
    parrafos, corpus: parrafos.parquet y corpus_limpio.parquet.
    diversificar: Recuperador.diversificar (quita además casi duplicados); sin ella, solo k y max_por_caso.
    Devuelve list[Fragmento] con f = 1…n en el orden en que van al prompt.
    """
    if diversificar:
        candidatos = diversificar(candidatos, k, max_por_caso)
    else:
        candidatos = candidatos[candidatos.groupby("caso_id").cumcount() < max_por_caso].head(k)
    fechas = dict(zip(corpus["doc_id"], corpus["fecha"]))
    frs = [fragmento(fila, parrafos, fechas) for _, fila in candidatos.iterrows()]
    # Se quitan fragmentos enteros desde el de peor posición; queda al menos uno
    while len(frs) > 1 and sum(tokens_aprox(formatear_fragmento(fr)) for fr in frs) > max_tokens:
        frs.pop()
    frs.sort(key=lambda fr: (fr.anio is None, fr.anio or 0))   # estable: a igual año, el más relevante primero
    for i, fr in enumerate(frs, 1):
        fr.f = i
    return frs
