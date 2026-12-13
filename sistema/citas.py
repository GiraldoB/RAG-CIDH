"""Citas: el LLM escribe etiquetas cerradas ([F2, párr. 127]) y aquí se validan y se convierten en citas.

El modelo nunca redacta el nombre del caso ni la fecha dentro de una cita: salen de los metadatos del fragmento.
"""
import re
import unicodedata

from .tipos import Cita

# [F2, párr. 127] · [F2, párrs. 127 y 128] · [F2, párrs. 127-129] · [F4, punto 3] · [F5] (fragmento sin párrafos numerados)
RE_ETIQUETA = re.compile(r"\s*\[F(\d+)(?:,\s*(?:p[áa]rrs?\.?|puntos?)\s*([\d\s,y\-–a]+))?\]", re.I)
RE_RANGO = re.compile(r"(\d+)\s*(?:[-–]|a)\s*(\d+)")
# Menciones escritas de memoria: «Caso Velásquez Rodríguez Vs. Honduras»
RE_CASO = re.compile(r"\b[Cc]aso\s+((?:[\w.'’\"“”()-]+\s+){1,12}?)[Vv][Ss]\.?\s+[A-ZÁÉÍÓÚÑ]\w+")
MINUSCULAS = {"y", "e", "o", "de", "del", "la", "las", "los", "el", "en", "otro", "otra", "otros", "otras"}
MAX_RANGO = 20   # un rango más largo que esto no es una cita verificable
# Varias etiquetas en un corchete: [F2, párr. 244; F3, párr. 156] (lo hace qwen2.5)
RE_GRUPO = re.compile(r"\[\s*(F\d+[^\[\]]*?(?:;\s*F\d+[^\[\]]*?)+)\s*\]", re.I)


def separar(texto):
    """«[F2, párr. 244; F3, párr. 156]» -> «[F2, párr. 244][F3, párr. 156]». No toca lo demás."""
    return RE_GRUPO.sub(lambda m: "".join(f"[{s.strip()}]" for s in m.group(1).split(";")), texto)


def _numeros(texto):
    """«127 y 128», «127-129» -> [127, 128, 129]."""
    nums = []
    for a, b in RE_RANGO.findall(texto):
        a, b = int(a), int(b)
        nums += range(a, b + 1) if 0 <= b - a <= MAX_RANGO else [a, b]
    nums += [int(n) for n in re.findall(r"\d+", RE_RANGO.sub(" ", texto))]
    return sorted(set(nums))


def extraer(texto):
    """Etiquetas del texto: lista de (coincidencia, número de fragmento, párrafos). Párrafos vacío = [F5] solo."""
    return [(m, int(m.group(1)), _numeros(m.group(2) or "")) for m in RE_ETIQUETA.finditer(texto)]


def clave(f, parrafo):
    return f"F{f}" if parrafo is None else f"F{f}:{parrafo}"


def validar(texto, fragmentos):
    """Devuelve (por_etiqueta, escritas, invalidas).

    por_etiqueta: para cada etiqueta, (coincidencia, [(fragmento, párrafo)] válidos).
    Una cita es válida si el fragmento está en el contexto y el párrafo se mostró dentro de ese fragmento.
    «[F5]» sin párrafo solo vale si el fragmento no tiene párrafos numerados.
    """
    por_f = {fr.f: fr for fr in fragmentos}
    por_etiqueta, escritas, invalidas = [], [], []
    for m, f, parrafos in extraer(texto):
        fr, validas = por_f.get(f), []
        for p in parrafos or [None]:
            escritas.append(clave(f, p))
            if fr is not None and (p in fr.numeros if p is not None else not fr.numeros):
                validas.append((fr, p))
            else:
                invalidas.append(clave(f, p))
        por_etiqueta.append((m, validas))
    return por_etiqueta, escritas, invalidas


def titulo_cita(titulo):
    """«caso baena ricardo y otros vs. panamá» -> «Caso Baena Ricardo y otros Vs. Panamá»."""
    palabras = [p if p in MINUSCULAS else "Vs." if p in ("vs.", "vs") else p[:1].upper() + p[1:]
                for p in str(titulo).split()]
    return " ".join(palabras)[:1].upper() + " ".join(palabras)[1:]


def referencia(fr, parrafo):
    """Cita en el formato de la Corte, armada con los metadatos del corpus."""
    cuando = f"Sentencia de {fr.fecha}" if fr.fecha else f"Sentencia de {fr.anio}" if fr.anio else "Sentencia"
    donde = "" if parrafo is None else f", punto resolutivo {parrafo}" if fr.parte == "resolutivos" else f", párr. {parrafo}"
    return f"Corte IDH. {titulo_cita(fr.titulo)}. {cuando}{donde}."


def formatear(texto, fragmentos):
    """Cambia las etiquetas por números y devuelve (texto, citas, escritas, invalidas).

    Las citas inválidas se quitan del texto. Dos etiquetas al mismo párrafo comparten número.
    """
    por_etiqueta, escritas, invalidas = validar(texto, fragmentos)
    numero, citas, partes, fin = {}, [], [], 0
    for m, validas in por_etiqueta:
        marcas = []
        for fr, p in validas:
            k = (fr.doc_id, fr.parte, p)
            if k not in numero:
                numero[k] = len(citas) + 1
                citas.append(Cita(numero[k], fr.doc_id, p, referencia(fr, p),
                                  fr.texto_de(p) if p is not None else "\n\n".join(t for _, t in fr.parrafos)))
            marcas.append(numero[k])
        partes.append(texto[fin:m.start()])
        partes.append("".join(f" [{n}]" for n in sorted(set(marcas))))
        fin = m.end()
    partes.append(texto[fin:])
    return "".join(partes), citas, escritas, invalidas


def _plano(s):
    s = unicodedata.normalize("NFD", s.lower())
    return re.sub(r"[^a-z0-9 ]", " ", "".join(c for c in s if unicodedata.category(c) != "Mn")).split()


def menciones_sin_respaldo(texto, fragmentos):
    """Casos nombrados en el texto que no están entre los fragmentos: el modelo habló de memoria."""
    titulos = [set(_plano(fr.titulo)) - MINUSCULAS - {"caso", "vs"} for fr in fragmentos]
    fuera = []
    for m in RE_CASO.finditer(texto):
        nombre = set(_plano(m.group(1))) - MINUSCULAS
        # shortcut: basta que el nombre comparta la mitad de sus palabras con un título; afinar si hay falsos positivos
        if nombre and not any(len(nombre & t) * 2 >= len(nombre) for t in titulos):
            fuera.append(m.group(0))
    return fuera
