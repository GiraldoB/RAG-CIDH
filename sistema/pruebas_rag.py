"""Prueba el paquete rag con datos sintéticos: sin Drive, sin GPU y sin LLM.

Uso:  python sistema/pruebas_rag.py   (con CORTEIDH_BASE en la carpeta del proyecto (por defecto, la de arriba de sistema/))
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
CURSO = Path(os.environ.get("CORTEIDH_BASE", Path(__file__).resolve().parents[1]))   # raíz del proyecto: notebook y clasificacion/comun.py

from sistema import citas
from sistema.config import Config
from sistema.contexto import formatear_contexto, formatear_fragmento, tokens_aprox
from sistema.secciones import asignar
import pandas as pd
from sistema.generador import mensajes
from sistema.tipos import Fragmento

ok = 0


def check(cond, msg):
    global ok
    assert cond, msg
    ok += 1


F1 = Fragmento(1, "d1_sentencia", "d1_sentencia_chunk_0001", "caso palamara iribarne vs. chile", "22 de noviembre de 2005",
               2005, "fondo", "VIII. ARTÍCULO 13", "cuerpo", [(79, "La Corte ha señalado que…"), (80, "En el presente caso…")])
F2 = Fragmento(2, "d2_sentencia", "d2_sentencia_chunk_0040", "caso baena ricardo y otros vs. panamá", None,
               2003, "competencia", "PUNTOS RESOLUTIVOS", "resolutivos", [(3, "Declara que el Estado…")])
F3 = Fragmento(3, "d3_sentencia", "d3_sentencia_chunk_0002", "caso loayza tamayo vs. perú", None,
               None, None, "Sin sección", "cuerpo", [(None, "Texto de una sentencia antigua sin numeración.")])
FRAGS = [F1, F2, F3]

# ── 1. Configuración ──
os.environ.pop("RAG_K_FRAGMENTOS", None)
check(Config().k_fragmentos == 8 and Config().llm_url.endswith("/v1"), "valores por defecto")
os.environ["RAG_K_FRAGMENTOS"] = "12"
os.environ["CORTEIDH_BASE"] = "datos"
c = Config()
check(c.k_fragmentos == 12 and isinstance(c.k_fragmentos, int), "la variable de entorno cambia el valor y conserva el tipo")
check(c.caracteristicas == Path("datos/procesado/caracteristicas"), "rutas a partir de CORTEIDH_BASE")
os.environ["RAG_K_FRAGMENTOS"] = ""
check(Config().k_fragmentos == 8, "una variable vacía usa el valor por defecto")

# ── 2. Extracción de etiquetas ──
ext = lambda t: [(f, p) for _, f, p in citas.extraer(t)]
check(ext("Dice algo [F2, párr. 127].") == [(2, [127])], "etiqueta simple")
check(ext("[F1, párrs. 3 y 5]") == [(1, [3, 5])], "dos párrafos con «y»")
check(ext("[F1, párrs. 3, 5 y 9]") == [(1, [3, 5, 9])], "lista de párrafos")
check(ext("[F1, párrs. 79-81] y [F1, párrs. 79–81]") == [(1, [79, 80, 81])] * 2, "rango con guion y con raya")
check(ext("[F4, punto 3] [F5]") == [(4, [3]), (5, [])], "punto resolutivo y fragmento sin párrafo")
check(ext("[F1, parr 79] [f1, Párr. 80]") == [(1, [79]), (1, [80])], "sin tilde, sin punto y en minúscula")
check(ext("Ver [1] y el artículo 8.1 [sic].") == [], "los corchetes que no son etiquetas se ignoran")
check(ext("[F1, párrs. 1-900]") == [(1, [1, 900])], "un rango enorme no se expande")
check(ext(citas.separar("X [F2, párr. 244; F3, párrs. 156 y 157;F5].")) == [(2, [244]), (3, [156, 157]), (5, [])],
      "varias etiquetas en un corchete, separadas por punto y coma")
check(citas.separar("Ver [nota; otra] y [F1, párr. 2].") == "Ver [nota; otra] y [F1, párr. 2].",
      "separar no toca corchetes que no son etiquetas")

# ── 3. Validación ──
_, escritas, invalidas = citas.validar("A [F1, párr. 79]. B [F9, párr. 3]. C [F1, párr. 500]. D [F2, punto 3].", FRAGS)
check(escritas == ["F1:79", "F9:3", "F1:500", "F2:3"], "citas escritas, en orden")
check(invalidas == ["F9:3", "F1:500"], "fragmento inexistente y párrafo que no se mostró en el fragmento")
check(citas.validar("[F3]", FRAGS)[2] == [], "[F3] vale si el fragmento no tiene párrafos numerados")
check(citas.validar("[F1]", FRAGS)[2] == ["F1"], "[F1] sin párrafo no vale si el fragmento sí los tiene")
check(citas.validar("[F3, párr. 2]", FRAGS)[2] == ["F3:2"], "párrafo inventado en un fragmento sin numeración")

# ── 4. Formato de la cita ──
check(citas.titulo_cita("caso baena ricardo y otros vs. panamá") == "Caso Baena Ricardo y otros Vs. Panamá", "título de cita")
check(citas.titulo_cita("caso de la masacre de la rochela vs. colombia") == "Caso de la Masacre de la Rochela Vs. Colombia",
      "las partículas quedan en minúscula")
check(citas.referencia(F1, 79) == "Corte IDH. Caso Palamara Iribarne Vs. Chile. Sentencia de 22 de noviembre de 2005, párr. 79.",
      "referencia con fecha y párrafo")
check(citas.referencia(F2, 3) == "Corte IDH. Caso Baena Ricardo y otros Vs. Panamá. Sentencia de 2003, punto resolutivo 3.",
      "sin fecha se usa el año; punto resolutivo")
check(citas.referencia(F3, None) == "Corte IDH. Caso Loayza Tamayo Vs. Perú. Sentencia.", "sin fecha, año ni párrafo")

# ── 5. De etiquetas a números ──
texto, lista, escritas, invalidas = citas.formatear(
    "La Corte sostuvo X [F1, párr. 79]. También Y [F1, párrs. 79 y 80]. Inventada [F7, párr. 1]. Ordenó Z [F2, punto 3].", FRAGS)
check(texto == "La Corte sostuvo X [1]. También Y [1] [2]. Inventada. Ordenó Z [3].", "números en orden; la inválida se quita")
check([(c.n, c.parrafo) for c in lista] == [(1, 79), (2, 80), (3, 3)], "el mismo párrafo comparte número")
check(lista[1].texto == "En el presente caso…" and lista[2].referencia.endswith("punto resolutivo 3."), "texto y referencia de cada cita")
check(invalidas == ["F7:1"] and len(escritas) == 5, "registro de citas escritas e inválidas")
texto, lista, _, _ = citas.formatear("Respuesta general sin citas.", FRAGS)
check(texto == "Respuesta general sin citas." and lista == [], "una respuesta sin citas queda igual")
check(citas.formatear("Antigua [F3].", FRAGS)[1][0].texto.startswith("Texto de una sentencia"), "cita a un fragmento sin numeración")

# ── 6. Menciones de memoria ──
fuera = citas.menciones_sin_respaldo(
    "Como en el Caso Palamara Iribarne Vs. Chile y en el caso Velásquez Rodríguez Vs. Honduras, la Corte…", FRAGS)
check(fuera == ["caso Velásquez Rodríguez Vs. Honduras"], "detecta el caso que no está en el contexto")
check(citas.menciones_sin_respaldo("En el caso Baena Ricardo y otros vs. Panamá se dijo…", FRAGS) == [], "caso presente: sin aviso")
check(citas.menciones_sin_respaldo("En este caso la Corte analizó el artículo 13.", FRAGS) == [], "«caso» sin «Vs.» no es una mención")

# ── 7. Contexto y prompt ──
ctx = formatear_contexto(FRAGS)
check(ctx.startswith("[F1] Caso Palamara Iribarne Vs. Chile · sentencia de fondo, 2005 · sección: VIII. ARTÍCULO 13\n[párr. 79] La Corte"),
      "cabecera del fragmento y párrafos numerados")
check("[punto 3] Declara que el Estado…" in ctx, "los resolutivos se rotulan como puntos")
check("[F3] Caso Loayza Tamayo Vs. Perú · sentencia, s.f." in ctx and "\nTexto de una sentencia antigua" in ctx,
      "fragmento sin año, tipo ni numeración")
check(tokens_aprox("una dos tres cuatro cinco") == 8, "aproximación de tokens: 1,6 por palabra")
m = mensajes("¿Qué es el plazo razonable?", ctx, aviso="La evidencia recuperada es débil.")
check([x["role"] for x in m] == ["system", "user"] and "[F2, párr. 127]" in m[0]["content"], "mensaje de sistema con las reglas")
check(m[1]["content"].index("FRAGMENTOS") < m[1]["content"].index("PREGUNTA") < m[1]["content"].index("AVISO"),
      "orden del mensaje de usuario: fragmentos, pregunta, aviso")

# ── 8. Secciones del RAG  ──
ch = pd.DataFrame({"chunk_id": ["a", "b", "c", "d", "e", "f"],
                   "seccion_canonica": ["Fondo", "Competencia", "Sin sección", "Otras", "Otras", "Otras"],
                   "seccion": ["VIII. FONDO", "III. COMPETENCIA", "Sin sección", "VII. ARTÍCULO 13", "IX. COSTAS",
                               "IV. RECONOCIMIENTO DE RESPONSABILIDAD"],
                   "archivo": [None, None, None, "d__00.md", "d__01.md", None]})
t = asignar(ch, pd.Series({"c": "Hechos", "a": "Prueba"}), pd.Series({"d__00.md": "Fondo", "d__01.md": "Hechos"}),
            pd.Series({"d__01.md": "Reparaciones"}))
check(t["seccion_rag"].tolist() == ["Fondo", "Otra", "Hechos", "Fondo", "Reparaciones", "Otra"], "clase de cada origen")
check(t["origen"].tolist() == ["título", "título", "referencia", "llm", "corrección", "título"],
      "la referencia solo vale para «Sin sección»; la corrección gana al LLM")
t = asignar(ch, pd.Series(dtype=object), pd.Series({"d__00.md": "Fondo", "d__01.md": "Hechos"}),
            pd.Series({"d__01.md": "Reparaciones"}), pd.Series({"d": "Otra", "e": "Fondo"}))
check(t["origen"].tolist()[3:5] == ["llm fragmento", "corrección"] and t.loc[3, "seccion_rag"] == "Otra",
      "la respuesta por fragmento gana a la de la sección; la corrección gana a las dos")
t = asignar(ch, pd.Series(dtype=object), pd.Series({"d__00.md": "Fondo"}), pd.Series({"d__01.md": "Reparaciones", "e": "Otra"}))
check(t["seccion_rag"].tolist()[3:5] == ["Fondo", "Otra"] and t.loc[4, "origen"] == "corrección",
      "una corrección por chunk_id gana a la de su archivo")
t = asignar(ch, pd.Series(dtype=object), pd.Series(dtype=object), pd.Series(dtype=object))
check(t.loc[3, "seccion_rag"] == "Sin clasificar" and t.loc[2, "origen"] == "sin clasificar", "sin respuesta: «Sin clasificar»")
try:
    asignar(ch, pd.Series({"c": "Hechos probados"}), pd.Series(dtype=object), pd.Series(dtype=object))
    falla = False
except AssertionError as e:
    falla = "no válida" in str(e)
check(falla, "una etiqueta fuera de las 7 clases falla")
F1.seccion_rag = "Fondo"
check(formatear_fragmento(F1).startswith(
    "[F1] Caso Palamara Iribarne Vs. Chile · sentencia de fondo, 2005 · sección: Fondo (VIII. ARTÍCULO 13)\n"),
      "cabecera con la clase y el título")
F3.seccion_rag = "Hechos"
check("· sección: Hechos\n" in formatear_fragmento(F3), "«Sin sección» muestra solo la clase")

# ── 9. Recuperador: celdas del notebook en un espacio de nombres propio ──
import numpy as np
from sistema.recuperador import Recuperador, cargar, celda

nb = {"cells": [{"cell_type": "markdown", "source": ["def f(x): # marca"]},
                {"cell_type": "code", "source": ["%matplotlib inline\n", "import math\n", "LIMITE = 2  # marca\n",
                                                 "tabla = cargar_algo()\n", "def f(x):\n", "    return min(x, LIMITE)\n"]}]}
ns = {}
cargar(nb, "# marca", ns)
check(ns["f"](5) == 2 and "math" in ns and "tabla" not in ns, "se cargan imports, funciones y MAYÚSCULAS; lo demás no se ejecuta")
check(celda(nb, "marca").startswith("%matplotlib"), "solo cuentan las celdas de código")

r = object.__new__(Recuperador)   # sin artefactos: solo el espacio de nombres que esperan las celdas
emb = np.eye(5, dtype=np.float32)
emb[4] = emb[3]                    # el chunk 4 es casi duplicado del 3
r.ns = {"np": np, "UMBRAL_CASI_DUPLICADO": 0.97, "embeddings": emb,
        "df_chunks": pd.DataFrame({"caso_id": ["A", "A", "B", "C", "D"]})}
cargar(json.load(open(CURSO / "proyecto_corregido.ipynb", encoding="utf-8")),
       "def buscar(consulta", r.ns)
cand = r.ns["df_chunks"].iloc[[1, 0, 3, 4, 2]]
check(r.diversificar(cand, 3, 1).index.tolist() == [1, 3, 2], "diversificar: uno por caso, sin casi duplicados, índices de df_chunks")
check(r.diversificar(cand, 5, 2).index.tolist() == [1, 0, 3, 2], "max_por_caso=2 deja dos del mismo caso")

from sistema.recuperador import con_filtro_tema
memb = pd.DataFrame({"caso_id": ["A", "C", "B"], "tema": [7, 7, 2]})
mascara = con_filtro_tema(r.ns["mascara_filtros"], r.ns["df_chunks"]["caso_id"].to_numpy(), memb)
check(mascara(tema=7).tolist() == [True, True, False, True, False], "tema: solo los chunks de los casos de ese tema")
check(mascara().tolist() == [True] * 5, "sin tema no se filtra nada")
try:
    con_filtro_tema(r.ns["mascara_filtros"], np.array(["A"]), None)(tema=1)
    check(False, "sin temas, pedir un tema debe fallar")
except ValueError:
    check(True, "sin casos_temas.parquet, pedir un tema falla con un mensaje claro")

# ── 10. Construcción del contexto (P4) ──
from sistema.contexto import construir_contexto

par = pd.DataFrame({"doc_id": ["a"] * 6 + ["b"] * 2, "orden": [5, 0, 1, 2, 3, 4, 0, 1],
                    "parte": ["cuerpo"] * 4 + ["resolutivos", "cuerpo", "cuerpo", "cuerpo"],
                    "num_parrafo": pd.array([None, None, 1, 2, 1, 3, 7, 8], dtype="Int64"),
                    "texto": ["Pie suelto", "A. Subtítulo", "Uno.", "Dos.", "Resuelve.", "Tres.", "Siete.", "Ocho."]})
corp = pd.DataFrame({"doc_id": ["a", "b"], "fecha": ["1 de enero de 2010", None]})
fila = lambda cid, doc, caso, anio, ini, fin, tipo="parrafos", texto="": dict(
    chunk_id=cid, doc_id=doc, caso_id=caso, titulo=f"caso {caso} vs. chile", anio=anio, tipo_sentencia="fondo",
    seccion="VIII. FONDO", parte="cuerpo", parr_ini=ini, parr_fin=fin, tipo_chunk=tipo, texto=texto, seccion_rag="Fondo")
cand = pd.DataFrame([fila("a1", "a", "x", 2010.0, 1, 2), fila("b1", "b", "y", 2001.0, 8, 8, "parrafo_largo", "Trozo de ocho."),
                     fila("a2", "a", "x", 2010.0, None, None, texto="Sin número."), fila("a3", "a", "x", 2010.0, 1, 1),
                     fila("c1", "c", "z", None, 3, 3, texto="Huérfano.")])
frs = construir_contexto(cand, par, corp, k=8, max_por_caso=2, max_tokens=5000)
check([fr.chunk_id for fr in frs] == ["b1", "a1", "a2", "c1"], "dos por caso; orden por año, sin año al final")
check([fr.f for fr in frs] == [1, 2, 3, 4], "etiquetas F1…Fn en el orden del prompt")
check(frs[1].parrafos == [(None, "A. Subtítulo"), (1, "Uno."), (2, "Dos.")],
      "expansión en orden: párrafos numerados de la misma parte y el subtítulo que los precede")
check(frs[0].parrafos == [(8, "Trozo de ocho.")], "párrafo largo: se queda el trozo con el número del párrafo")
check(frs[2].parrafos == [(None, "Sin número.")], "chunk sin número de párrafo: su texto, sin número")
check(frs[3].parrafos == [(3, "Huérfano.")], "si no aparecen los párrafos, el texto del chunk con su número")
check(frs[1].fecha == "1 de enero de 2010" and frs[1].anio == 2010 and frs[3].anio is None and frs[1].seccion_rag == "Fondo",
      "fecha del corpus, año entero y clase de sección")
res = construir_contexto(cand.assign(parte=["resolutivos"] + ["cuerpo"] * 4, parr_fin=[1, 8, None, 1, 3]), par, corp)
check(res[1].parrafos == [(1, "Resuelve.")] and "[punto 1]" in formatear_contexto(res), "los resolutivos no se mezclan con el cuerpo")
tope = sum(tokens_aprox(formatear_fragmento(fr)) for fr in frs[:3])
check([fr.chunk_id for fr in construir_contexto(cand, par, corp, max_tokens=tope)] == ["b1", "a1", "a2"],
      "recorte: sale el fragmento de peor posición, entero")
check(len(construir_contexto(cand, par, corp, max_tokens=1)) == 1, "con un tope imposible queda el mejor fragmento")
check([fr.chunk_id for fr in construir_contexto(cand, par, corp, k=2, diversificar=lambda c, k, m: c.iloc[[3, 4]])]
      == ["a3", "c1"], "usa la diversificación que recibe")
sin_tipo = construir_contexto(cand.assign(tipo_sentencia=float("nan"), seccion_rag=float("nan")), par, corp)[0]
check(sin_tipo.tipo_sentencia is None and sin_tipo.seccion_rag == "" and "nan" not in formatear_fragmento(sin_tipo),
      "tipo de sentencia y sección vacíos (NaN) no llegan al prompt como «nan»")
sin_titulo = construir_contexto(cand.assign(titulo=float("nan")), par, corp)
check(sin_titulo[0].titulo == "" and citas.menciones_sin_respaldo("Ver el caso Kimel.", sin_titulo) is not None,
      "un documento sin título (NaN) no rompe la revisión de menciones")

# ── 11. Generador (G2) ──
import requests
import sistema.generador as generador
from sistema.generador import generar

class RespuestaFalsa:
    """Imita lo que `requests.post` devuelve, sin tocar la red."""
    def __init__(self, contenido="La Corte sostuvo X [F1, párr. 79].", estado=200, extra=None):
        self.contenido, self.estado, self.extra = contenido, estado, extra or {}

    def raise_for_status(self):
        if self.estado >= 400:
            raise requests.HTTPError(f"HTTP {self.estado}")

    def json(self):
        datos = {"choices": [{"message": {"content": self.contenido}}]}
        if "fin" in self.extra:
            datos["choices"][0]["finish_reason"] = self.extra["fin"]
        if "uso" in self.extra:
            datos["usage"] = self.extra["uso"]
        return datos


cfg = Config(llm_url="http://servidor.falso/v1", llm_modelo="modelo-falso", llm_clave="clave-secreta",
             llm_temperatura=0.2, llm_max_tokens=321)
aviso = "Cita solo los párrafos mostrados."
llamadas = []

def post_falso(url, **opciones):
    llamadas.append((url, opciones))
    return RespuestaFalsa()

post_original = generador.requests.post
generador.requests.post = post_falso
try:
    texto = generar("¿Qué dijo la Corte?", ctx, cfg, aviso=aviso)
finally:
    generador.requests.post = post_original

url, opciones = llamadas[0]
check(url == "http://servidor.falso/v1/chat/completions", "el generador llama a /chat/completions")
check(opciones["json"] == {"model": "modelo-falso", "messages": mensajes("¿Qué dijo la Corte?", ctx, aviso=aviso),
                           "temperature": 0.2, "max_tokens": 321}, "cuerpo con modelo, mensajes, temperatura y tope de tokens")
check(opciones["timeout"] == generador.TIEMPO_ESPERA == 300, "tiempo de espera de 300 s")
check(opciones["headers"] == {"Authorization": "Bearer clave-secreta"}, "cabecera con la clave cuando no está vacía")
check(texto == "La Corte sostuvo X [F1, párr. 79].", "devuelve choices[0].message.content")
check(texto.uso is None and texto.fin is None, "sin usage ni finish_reason, la Salida los deja en None")

uso = {"prompt_tokens": 6100, "completion_tokens": 321, "total_tokens": 6421}
generador.requests.post = lambda url, **o: RespuestaFalsa(extra={"uso": uso, "fin": "length"})
try:
    texto = generar("¿Qué dijo la Corte?", ctx, cfg)
finally:
    generador.requests.post = post_original
check(isinstance(texto, str) and texto.uso == uso and texto.fin == "length",
      "la Salida guarda los tokens (usage) y el motivo de fin (finish_reason)")
generador.requests.post = lambda url, **o: RespuestaFalsa(contenido=None)
try:
    texto = generar("¿Qué dijo la Corte?", ctx, cfg)
finally:
    generador.requests.post = post_original
check(texto == "", "un contenido nulo del servidor se vuelve texto vacío, sin error")

sin_clave = Config(llm_url="http://servidor.falso/v1", llm_modelo="modelo-falso", llm_clave="")
generador.requests.post = post_falso
try:
    generar("¿Qué dijo la Corte?", ctx, sin_clave)
finally:
    generador.requests.post = post_original
check("Authorization" not in llamadas[1][1]["headers"], "sin clave no se envía la cabecera Authorization")

intentos = []

def post_inestable(url, **opciones):
    intentos.append(1)
    if len(intentos) == 1:
        raise requests.ConnectionError("conexión rechazada")
    return RespuestaFalsa("Respuesta del segundo intento.")

generador.requests.post = post_inestable
try:
    texto = generar("¿Qué dijo la Corte?", ctx, cfg)
finally:
    generador.requests.post = post_original
check(texto == "Respuesta del segundo intento." and len(intentos) == 2, "reintenta una vez ante ConnectionError")

lentos = []

def post_lento(url, **opciones):
    lentos.append(1)
    if len(lentos) == 1:
        raise requests.Timeout("tiempo agotado")
    return RespuestaFalsa("Respuesta tras el tiempo agotado.")

generador.requests.post = post_lento
try:
    texto = generar("¿Qué dijo la Corte?", ctx, cfg)
finally:
    generador.requests.post = post_original
check(texto == "Respuesta tras el tiempo agotado." and len(lentos) == 2, "también reintenta una vez ante Timeout")

def post_caido(url, **opciones):
    raise requests.ConnectionError("conexión rechazada")

generador.requests.post = post_caido
try:
    generar("¿Qué dijo la Corte?", ctx, cfg)
    mensaje = ""
except RuntimeError as error:
    mensaje = str(error)
finally:
    generador.requests.post = post_original
check("http://servidor.falso/v1/chat/completions" in mensaje and "Ollama" in mensaje and "corriendo" in mensaje,
      "si fallan los dos intentos, el error dice la URL y sugiere revisar Ollama")

cuenta_http = []

def post_500(url, **opciones):
    cuenta_http.append(1)
    return RespuestaFalsa(estado=500)

generador.requests.post = post_500
try:
    generar("¿Qué dijo la Corte?", ctx, cfg)
    fallo = None
except requests.HTTPError as error:
    fallo = error
finally:
    generador.requests.post = post_original
check(isinstance(fallo, requests.HTTPError) and len(cuenta_http) == 1, "un error HTTP se propaga sin reintento")

# ── 12. API (A1) ──
from fastapi.testclient import TestClient
import sistema.api as api
import sistema.responder as modulo_responder
from sistema.tipos import Cita, Respuesta

llamadas_api = []

def responder_falso(pregunta, recuperador, config, generar=None, **filtros):
    """Sustituye a sistema.responder.responder: no toca el recuperador ni el LLM."""
    llamadas_api.append({"pregunta": pregunta, "recuperador": recuperador, "config": config, "filtros": filtros})
    return Respuesta(
        respuesta="La Corte sostuvo X [1].",
        citas=[Cita(1, "d1_sentencia", 79, "Corte IDH. Caso Palamara Iribarne Vs. Chile. Sentencia de 22 de noviembre de 2005, párr. 79.",
                    "La Corte ha señalado que…")],
        fragmentos=[F1],
        evidencia="suficiente",
        advertencias=["Aviso de prueba."],
        modelo="modelo-falso")

original = modulo_responder.responder
modulo_responder.responder = responder_falso
try:
    cliente = TestClient(api.app)
    r = cliente.post("/preguntar", json={"pregunta": "  ¿Qué dijo la Corte sobre el plazo razonable?  ",
                                         "estado": "perú", "anio_min": 2010})
    datos = r.json()
    salud = cliente.get("/salud")
    sin_pregunta = cliente.post("/preguntar", json={"estado": "perú"})
    vacia = cliente.post("/preguntar", json={"pregunta": "   "})
    cliente.post("/preguntar", json={"pregunta": "libertad de expresión", "articulo": "13"})
    filtro_articulo = llamadas_api[-1]["filtros"]
    pagina = cliente.get("/")
    estaticos = {ruta: cliente.get(ruta) for ruta in ("/web/app.js", "/web/vista.js", "/web/estilos.css", "/web/ejemplos.js",
                                                      "/web/fuentes/inter-latin.woff2", "/web/fuentes/newsreader-latin.woff2")}
    icono_pagina = cliente.get("/favicon.ico")
finally:
    modulo_responder.responder = original

check(r.status_code == 200, "POST /preguntar responde 200")
check(datos == {"respuesta": "La Corte sostuvo X [1].",
                "citas": [{"n": 1, "doc_id": "d1_sentencia", "caso": "Caso Palamara Iribarne Vs. Chile",
                           "fecha": "22 de noviembre de 2005", "parrafo": 79, "texto": "La Corte ha señalado que…",
                           "referencia": "Corte IDH. Caso Palamara Iribarne Vs. Chile. Sentencia de 22 de noviembre de 2005, párr. 79."}],
                "fragmentos": [{"f": 1, "doc_id": "d1_sentencia", "chunk_id": "d1_sentencia_chunk_0001",
                                "titulo": "caso palamara iribarne vs. chile", "fecha": "22 de noviembre de 2005",
                                "anio": 2005, "tipo_sentencia": "fondo", "seccion": "VIII. ARTÍCULO 13",
                                "parte": "cuerpo", "parrafos": [[79, "La Corte ha señalado que…"],
                                                                 [80, "En el presente caso…"]],
                                "seccion_rag": "Fondo"}],
                "evidencia": "suficiente", "advertencias": ["Aviso de prueba."], "modelo": "modelo-falso",
                "filtros": {"estado": "perú", "anio_min": 2010}}, "JSON de §2.11")
check(filtro_articulo == {"articulo": 13}, "el artículo llega como entero, como lo guarda articulos_violados")
check(llamadas_api[0]["pregunta"] == "¿Qué dijo la Corte sobre el plazo razonable?", "la pregunta llega sin espacios sobrantes")
check(llamadas_api[0]["filtros"] == {"estado": "perú", "anio_min": 2010}, "los filtros llegan a responder")
check(isinstance(llamadas_api[-1]["recuperador"], api.RecuperadorPerezoso)
      and not llamadas_api[-1]["recuperador"].cargado, "el recuperador llega perezoso: no se cargan los índices")
check(llamadas_api[-1]["recuperador"] is api.obtener_recuperador(), "un solo recuperador para todas las peticiones")
check(salud.status_code == 200 and salud.json() == {"estado": "ok", "modelo": api.CONFIG.llm_modelo},
      "/salud responde ok con el modelo de la configuración")
check(sin_pregunta.status_code == 422 and vacia.status_code == 422, "422 si falta la pregunta o está vacía")
check(pagina.status_code == 200 and "text/html" in pagina.headers["content-type"]
      and 'src="web/app.js"' in pagina.text and len(llamadas_api) == 2, "GET / sirve la página sin llamar a responder")
check(all(r.status_code == 200 for r in estaticos.values()) and 'fetch("preguntar"' in estaticos["/web/app.js"].text
      and "javascript" in estaticos["/web/app.js"].headers["content-type"], "/web/ sirve los módulos y estilos de la página")
check(estaticos["/web/fuentes/inter-latin.woff2"].headers["content-type"] == "font/woff2", "las fuentes locales salen como font/woff2")
check(icono_pagina.status_code == 200 and "svg" in icono_pagina.headers["content-type"], "/favicon.ico responde con el SVG")

# ── 13. API de temas (explorar sin consulta) ──
import types
falso = types.SimpleNamespace(
    listar_temas=lambda: pd.DataFrame({"tema": [2], "nombre": ["Desaparición forzada"], "descripcion": ["d"], "casos": [40]}),
    casos_por_tema=lambda tema, estado=None, desde=None, hasta=None: pd.DataFrame(
        {"caso_id": ["c1"], "titulo": ["Caso x vs. perú"], "estado": [estado or "Perú"], "anio": [float("nan")],
         "n": [5], "frac": [0.4]}))
original, api._explorar = api._explorar, lambda: falso
t, k = cliente.get("/temas").json(), cliente.get("/temas/2/casos", params={"estado": "chile"}).json()
api._explorar = original
check(t == [{"tema": 2, "nombre": "Desaparición forzada", "descripcion": "d", "casos": 40}], "/temas da número, nombre y casos")
check(k[0]["titulo"] == "Caso X Vs. Perú" and k[0]["anio"] is None and k[0]["estado"] == "chile" and k[0]["fraccion"] == 0.4,
      "/temas/{t}/casos da el título citable, año vacío como null y pasa los filtros")

# ── 14. responder() y línea de comandos (P5) ──
import tempfile
from sistema.responder import responder as responder_real, AVISO_DEBIL, SIN_CANDIDATOS
from sistema.__main__ import texto_salida


class RecuperadorFalso:
    """Lo que responder() usa del recuperador, con dos chunks de un caso y uno de otro."""
    parrafos = pd.DataFrame({"doc_id": ["a", "a", "b"], "orden": [0, 1, 0], "parte": ["cuerpo"] * 3,
                             "num_parrafo": pd.array([79, 80, 12], dtype="Int64"),
                             "texto": ["La Corte ha señalado X.", "En el presente caso Y.", "El plazo razonable Z."]})
    corpus = pd.DataFrame({"doc_id": ["a", "b"], "fecha": ["22 de noviembre de 2005", None]})

    def __init__(self, coseno=0.85, vacio=False):
        self.coseno, self.vacio, self.filtros = coseno, vacio, None

    def candidatos(self, consulta, n=40, **filtros):
        self.filtros = filtros
        filas = [dict(chunk_id=c, doc_id=d, caso_id=d, titulo=t, anio=y, tipo_sentencia="fondo", seccion="VIII. FONDO",
                      parte="cuerpo", parr_ini=i, parr_fin=f, tipo_chunk="parrafos", texto="", seccion_rag="Fondo",
                      coseno=self.coseno)
                 for c, d, t, y, i, f in [("a1", "a", "caso palamara iribarne vs. chile", 2005.0, 79, 80),
                                          ("b1", "b", "caso suárez rosero vs. ecuador", 1997.0, 12, 12)]]
        return pd.DataFrame(filas[:0] if self.vacio else filas, columns=list(filas[0]))

    def diversificar(self, candidatos, k, max_por_caso):
        return candidatos.head(k)


def generador_falso(*respuestas):
    """Devuelve las respuestas en orden y guarda los avisos que recibió."""
    pila, avisos = list(respuestas), []

    def generar(pregunta, contexto, config, aviso=None):
        avisos.append(aviso)
        return pila.pop(0)
    return generar, avisos


with tempfile.TemporaryDirectory() as tmp:
    cfg5 = Config(base=Path(tmp), llm_modelo="modelo-falso", umbral_evidencia=0.0)
    leer = lambda: [json.loads(l) for l in cfg5.registro.read_text(encoding="utf-8").splitlines()]
    rec = RecuperadorFalso()

    gen, avisos = generador_falso("Sostuvo X [F2, párr. 79]. En 1997 dijo Z [F1, párr. 12].")
    r = responder_real("¿Qué dijo la Corte?", rec, cfg5, generar=gen, pregunta_id="R001", estado="chile")
    check(r.respuesta == "Sostuvo X [1]. En 1997 dijo Z [2]." and len(r.citas) == 2 and avisos == [None],
          "cita válida: números en orden de aparición, sin reintento ni aviso")
    check(r.citas[0].referencia.endswith("Sentencia de 22 de noviembre de 2005, párr. 79.") and r.citas[0].texto
          == "La Corte ha señalado X.", "la cita lleva la referencia con la fecha del corpus y el texto del párrafo")
    check([fr.chunk_id for fr in r.fragmentos] == ["b1", "a1"] and rec.filtros == {"estado": "chile"},
          "fragmentos en orden por año; los filtros llegan al recuperador")
    linea = leer()[-1]
    claves = {"pregunta_id", "pregunta", "filtros", "modelo", "config", "candidatos", "coseno_max", "evidencia",
              "fragmentos", "respuesta_cruda", "citas_escritas", "citas_invalidas", "reintento", "respuesta_final",
              "advertencias", "segundos"}
    check(claves <= set(linea) and linea["pregunta_id"] == "R001" and linea["config"]["k"] == 8
          and linea["fragmentos"][1]["parrafos"] == [79, 80] and linea["fragmentos"][1]["texto"].startswith("[F2] Caso")
          and linea["reintento"] is False, "línea de registro con todos los campos de la especificación (§5)")

    gen, avisos = generador_falso("Dijo X [F9, párr. 3].", "Dijo X [F2, párr. 80].")
    r = responder_real("¿Qué dijo?", rec, cfg5, generar=gen)
    linea = leer()[-1]
    check(len(avisos) == 2 and "F9:3" in avisos[1] and r.respuesta == "Dijo X [1]." and r.advertencias == [],
          "cita inválida: un reintento que dice cuál falló; si el segundo intento es válido, sin advertencia")
    check(linea["reintento"] and linea["citas_invalidas"] == ["F9:3"] and linea["citas_invalidas_final"] == []
          and linea["respuesta_cruda"] == "Dijo X [F9, párr. 3].", "el registro guarda las citas del primer intento")

    gen, avisos = generador_falso("Dijo X [F9, párr. 3].", "Insiste [F2, párr. 500].")
    r = responder_real("¿Qué dijo?", rec, cfg5, generar=gen)
    check(len(avisos) == 2 and r.respuesta == "Insiste." and "Se quitó 1 cita" in r.advertencias[0],
          "si el reintento también falla: se quita la cita y queda la advertencia; no hay un tercer intento")

    gen, avisos = generador_falso("Como en el caso Velásquez Rodríguez Vs. Honduras, X [F2, párr. 79].",
                                  "Igual: caso Velásquez Rodríguez Vs. Honduras [F2, párr. 79].")
    r = responder_real("¿Qué dijo?", rec, cfg5, generar=gen)
    check(len(avisos) == 2 and "Velásquez" in avisos[1] and "memoria del modelo" in r.advertencias[0],
          "un caso nombrado que no está en el contexto dispara el reintento y, si persiste, la advertencia")

    gen, avisos = generador_falso("El control de convencionalidad es una doctrina de la Corte.")
    r = responder_real("¿Qué es el control de convencionalidad?", rec, cfg5, generar=gen)
    check(r.citas == [] and len(avisos) == 1 and r.advertencias == [] and not leer()[-1]["reintento"],
          "respuesta general sin citas: válida, sin reintento")

    cortada = generador.Salida("Dijo X [F2, párr. 79] y luego")
    cortada.uso, cortada.fin = {"prompt_tokens": 5000, "completion_tokens": 900}, "length"
    r = responder_real("¿Qué dijo?", rec, cfg5, generar=generador_falso(cortada)[0])
    linea = leer()[-1]
    check(any("tope de 900 tokens" in a for a in r.advertencias) and linea["fin_final"] == "length"
          and linea["uso_primer_intento"]["completion_tokens"] == 900 and linea["uso_final"] is None
          and linea["config"]["max_tokens_respuesta"] == 900,
          "respuesta cortada por longitud: advertencia y tokens en el registro")

    cfg5.umbral_evidencia = 0.9
    gen, avisos = generador_falso("No hay respaldo suficiente.")
    r = responder_real("¿Algo raro?", rec, cfg5, generar=gen)
    check(r.evidencia == "debil" and avisos == [AVISO_DEBIL] and leer()[-1]["coseno_max"] == 0.85,
          "compuerta: coseno bajo el umbral marca evidencia débil y avisa al modelo, sin bloquear")
    cfg5.umbral_evidencia = 0.0

    gen, avisos = generador_falso()
    r = responder_real("¿Algo?", RecuperadorFalso(vacio=True), cfg5, generar=gen, anio_min=2030)
    check(r.respuesta == SIN_CANDIDATOS and avisos == [] and r.evidencia == "debil" and leer()[-1]["candidatos"] == [],
          "sin candidatos no se llama al modelo y se registra igual")

    n = len(leer())
    responder_real("¿Qué dijo?", rec, cfg5, generar=generador_falso("Nada.")[0], registrar=False)
    check(len(leer()) == n, "registrar=False no escribe en el registro")

    r = responder_real("¿Qué dijo?", rec, cfg5, generar=generador_falso("Dijo X [F2, párr. 79].")[0], registrar=False)
    r.evidencia, r.advertencias = "debil", ["Algo."]
    s = texto_salida(r)
    check(s.startswith("Dijo X [1].\n\nFuentes\n[1] Corte IDH. Caso Palamara Iribarne Vs. Chile.")
          and "evidencia recuperada es débil" in s and s.endswith("Advertencia: Algo."),
          "línea de comandos: respuesta, fuentes, aviso de evidencia y advertencias")

print(f"\nOK: {ok} comprobaciones")
