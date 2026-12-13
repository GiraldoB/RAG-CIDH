"""Juez LLM sobre las respuestas del RAG.

Uso:
    python evaluacion/rag/juez.py --autoprueba
    python evaluacion/rag/juez.py --corrida desarrollo --registro RUTA --preguntas RUTA --limite 5

Lee procesado/rag/registro.jsonl, llama al juez con las variables RAG_JUEZ_* (un modelo distinto del generador)
y escribe procesado/rag/juicios_<corrida>.jsonl, la entrada de metricas.py. El código, no el juez, decide si una cita
existe: la lista sale de la respuesta y `citas_invalidas` del registro.
"""
import argparse
import json
import os
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
from sistema.citas import clave, extraer                    # noqa: E402
from sistema.generador import _post_con_reintento          # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")

PROMPT = (Path(__file__).parent / "prompts" / "juez.txt").read_text(encoding="utf-8")
CLASES = {"jurisprudencial", "general", "meta"}
RESPALDOS = {"si", "parcial", "no", "na"}
RESPALDOS_CITA = {"si", "parcial", "no"}
CUBIERTOS = {"si", "parcial", "no"}

RE_ETIQUETA_CITA = re.compile(r"\[F\d+[^\]]*\]", re.I)
RE_CORTE = re.compile(r"(?<=[.!?])\s+")
RE_ETIQUETA_JUEZ = re.compile(r"F\s*(\d+)(?:\s*[:,]?\s*(?:p[áa]rrs?\.?|puntos?)?\s*(\d+))?", re.I)
# Un punto final de abreviatura no cierra oración («párr.», «Vs.», «No.», «art.»)
ABREVIATURAS = ["párrs", "párr", "parrs", "parr", "arts", "art", "núm", "num", "págs", "pág", "vs", "inc", "cfr",
                "sra", "sr", "dra", "dr", "lic", "op", "cit"]
RE_ABREVIATURA = re.compile(r"(?<!\w)(" + "|".join(ABREVIATURAS) + r")\.", re.I)
RE_ABREVIATURA_NO = re.compile(r"(?<!\w)(No)\.")   # solo «No.» mayúscula: «no.» puede cerrar una oración


def _env(nombre, defecto, tipo=str):
    valor = os.environ.get(nombre)
    return defecto if valor in (None, "") else tipo(valor)


@dataclass
class JuezConfig:
    """Las variables del juez, separadas de la configuración del generador."""
    url: str = field(default_factory=lambda: _env("RAG_JUEZ_URL", "http://localhost:11434/v1"))
    modelo: str = field(default_factory=lambda: _env("RAG_JUEZ_MODELO", ""))
    clave: str = field(default_factory=lambda: _env("RAG_JUEZ_CLAVE", ""))
    temperatura: float = field(default_factory=lambda: _env("RAG_JUEZ_TEMPERATURA", 0.0, float))
    max_tokens: int = field(default_factory=lambda: _env("RAG_JUEZ_MAX_TOKENS", 2000, int))


def dividir_oraciones(texto):
    """Divide la respuesta sin cortar dentro de una etiqueta [F2, párr. 127] ni tras abreviaturas."""
    if not texto or not texto.strip():
        return []
    etiquetas = []

    def guardar(m):
        etiquetas.append(m.group(0))
        return f"\x00{len(etiquetas) - 1}\x00"

    t = RE_ETIQUETA_CITA.sub(guardar, texto.strip())
    t = RE_ABREVIATURA.sub(lambda m: m.group(1) + "\x01", t)
    t = RE_ABREVIATURA_NO.sub(lambda m: m.group(1) + "\x01", t)
    partes = [p.strip() for p in RE_CORTE.split(t) if p.strip()]
    return [re.sub(r"\x00(\d+)\x00", lambda m: etiquetas[int(m.group(1))], p).replace("\x01", ".") for p in partes]


def citas_de(oracion):
    """Etiquetas escritas en una oración, en el formato del registro («F2:127»)."""
    return [clave(f, p) for _, f, parrafos in extraer(oracion) for p in (parrafos or [None])]


def _etiqueta(valor):
    """«F2:127», «F2, párr. 127» y «F5» -> el formato del registro; lo irreconocible se deja tal cual."""
    m = RE_ETIQUETA_JUEZ.search(str(valor))
    if not m:
        return str(valor).strip()
    return clave(int(m.group(1)), int(m.group(2)) if m.group(2) else None)


def mensaje_usuario(pregunta, fragmentos, oraciones, puntos):
    """Las cuatro secciones de §4, en mayúsculas y en orden: pregunta, fragmentos, respuesta y puntos clave."""
    lineas = ["PREGUNTA", "", pregunta.strip(), "", "FRAGMENTOS", "", fragmentos.strip() or "(sin fragmentos)", "",
              "RESPUESTA", ""]
    lineas += [f"[{i}] {o}" for i, o in enumerate(oraciones, 1)]
    lineas += ["", "PUNTOS CLAVE", ""]
    lineas += [f"{i}. {p}" for i, p in enumerate(puntos, 1)] or ["(sin puntos clave)"]
    return "\n".join(lineas)


def _leer_json(crudo):
    """JSON de la salida; tolera las vallas ```json que algunos servidores añaden."""
    t = re.sub(r"^```[a-zA-Z]*\s*", "", crudo.strip())
    t = re.sub(r"\s*```$", "", t)
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", t, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
        raise ValueError("la salida del juez no es JSON") from None


def _revisar(datos, n_oraciones, n_puntos):
    """(errores de forma, oraciones sin juicio, puntos clave sin juicio). Los índices faltantes se completan con «no»."""
    errores = []
    if not isinstance(datos, dict):
        return ["la salida no es un objeto JSON"], [], []
    if not isinstance(datos.get("rechazo"), bool):
        errores.append("«rechazo» no es true/false")

    oraciones = datos.get("oraciones")
    if not isinstance(oraciones, list):
        errores.append("«oraciones» no es una lista")
        oraciones = []
    vistas = set()
    for o in oraciones:
        if not isinstance(o, dict):
            errores.append("una oración no es un objeto")
            continue
        i = o.get("i")
        if not isinstance(i, int) or isinstance(i, bool):
            errores.append(f"índice de oración inválido: {i!r}")
            continue
        if not 1 <= i <= n_oraciones:   # oración que no existe (los jueces pequeños parten las listas): se descarta
            continue
        vistas.add(i)
        if o.get("clase") not in CLASES:
            errores.append(f"oración {i}: clase inválida")
        if not isinstance(o.get("necesita_cita"), bool):
            errores.append(f"oración {i}: «necesita_cita» no es true/false")
        if o.get("respaldo") not in RESPALDOS:
            errores.append(f"oración {i}: respaldo inválido")
        if not isinstance(o.get("atribucion_erronea"), bool):
            errores.append(f"oración {i}: «atribucion_erronea» no es true/false")
        citas = o.get("citas")
        if not isinstance(citas, list):
            errores.append(f"oración {i}: «citas» no es una lista")
            continue
        for c in citas:
            if not isinstance(c, dict) or not isinstance(c.get("etiqueta"), str) or not c["etiqueta"].strip():
                errores.append(f"oración {i}: cita sin etiqueta")
            elif c.get("respalda") not in RESPALDOS_CITA:
                errores.append(f"oración {i}: cita {c['etiqueta']} con «respalda» inválido")

    puntos = datos.get("puntos_clave")
    if not isinstance(puntos, list):
        errores.append("«puntos_clave» no es una lista")
        puntos = []
    vistos_p = set()
    for p in puntos:
        if not isinstance(p, dict):
            errores.append("un punto clave no es un objeto")
            continue
        i = p.get("i")
        if not isinstance(i, int) or isinstance(i, bool):
            errores.append(f"índice de punto clave inválido: {i!r}")
            continue
        if not 1 <= i <= n_puntos:      # punto clave inventado (p. ej. cuando la pregunta no tiene): se descarta
            continue
        vistos_p.add(i)
        if p.get("cubierto") not in CUBIERTOS:
            errores.append(f"punto clave {i}: «cubierto» inválido")

    return errores, sorted(set(range(1, n_oraciones + 1)) - vistas), sorted(set(range(1, n_puntos + 1)) - vistos_p)


def _normalizar(datos, oraciones, n_puntos, invalidas):
    """Pone la salida del juez en el formato de metricas.py y añade `valida` a cada cita (lo decide el código)."""
    por_i = {o["i"]: o for o in datos.get("oraciones", [])
             if isinstance(o, dict) and isinstance(o.get("i"), int) and not isinstance(o.get("i"), bool)}
    salida, sin_juicio = [], []
    for i, texto in enumerate(oraciones, 1):
        j = por_i.get(i)
        if j is None:
            sin_juicio.append(i)
            clase, necesita, respaldo, atribucion = "jurisprudencial", True, "no", False
        else:
            clase, necesita = j["clase"], j["necesita_cita"]
            respaldo, atribucion = j["respaldo"], j["atribucion_erronea"]
        respaldos = {}
        for c in j.get("citas", []) if j and isinstance(j.get("citas"), list) else []:
            if isinstance(c, dict) and isinstance(c.get("etiqueta"), str):
                respaldos[_etiqueta(c["etiqueta"])] = c.get("respalda", "no")
        citas = []
        for etiqueta in citas_de(texto):
            if etiqueta in invalidas:
                citas.append({"etiqueta": etiqueta, "valida": False})
            else:
                citas.append({"etiqueta": etiqueta, "valida": True, "respalda": respaldos.get(etiqueta, "no")})
        salida.append({"i": i, "clase": clase, "necesita_cita": necesita, "respaldo": respaldo, "citas": citas,
                       "atribucion_erronea": atribucion})

    puntos_por_i = {p["i"]: p for p in datos.get("puntos_clave", []) if isinstance(p, dict) and isinstance(p.get("i"), int)}
    puntos = [{"i": i, "cubierto": puntos_por_i.get(i, {}).get("cubierto", "no")} for i in range(1, n_puntos + 1)]
    return {"rechazo": bool(datos.get("rechazo")), "oraciones": salida, "puntos_clave": puntos,
            "sin_juicio": sin_juicio}


def _llamar(mensaje, cfg):
    if not cfg.modelo:
        raise RuntimeError("falta RAG_JUEZ_MODELO: el juez debe ser un modelo distinto del generador.")
    cuerpo = {"model": cfg.modelo,
              "messages": [{"role": "system", "content": PROMPT}, {"role": "user", "content": mensaje}],
              "temperature": cfg.temperatura, "max_tokens": cfg.max_tokens}
    cabeceras = {"Authorization": f"Bearer {cfg.clave}"} if cfg.clave else {}
    respuesta = _post_con_reintento(f"{cfg.url}/chat/completions", cuerpo, cabeceras)
    respuesta.raise_for_status()
    return respuesta.json()["choices"][0]["message"]["content"]


def juzgar_respuesta(pregunta, fragmentos, respuesta, citas_invalidas, puntos, cfg=None):
    """Juzga una respuesta. Un reintento si la salida no es el JSON pedido; las oraciones que el juez omita cuentan
    como «respaldo: no» (conservador) y se listan en `sin_juicio`."""
    cfg = cfg or JuezConfig()
    citas_invalidas = set(citas_invalidas or [])
    oraciones = dividir_oraciones(respuesta)
    if not oraciones:   # sin texto no hay nada que juzgar: es una abstención
        return {"rechazo": True, "oraciones": [],
                "puntos_clave": [{"i": i, "cubierto": "no"} for i in range(1, len(puntos) + 1)], "sin_juicio": []}

    mensaje = mensaje_usuario(pregunta, fragmentos, oraciones, puntos)
    datos = None
    for intento in (1, 2):
        crudo = _llamar(mensaje, cfg)
        try:
            datos = _leer_json(crudo)
        except ValueError as error:
            if intento == 2:
                raise RuntimeError(f"el juez no devolvió JSON tras dos intentos ({error}). "
                                   f"Última salida:\n{crudo[:500]}") from None
            mensaje += ("\n\nAVISO\n\nTu respuesta anterior no fue el JSON pedido: no era JSON válido. "
                        "Devuelve solo el JSON, sin texto antes ni después.")
            continue
        errores, faltan_o, faltan_p = _revisar(datos, len(oraciones), len(puntos))
        if not errores and not faltan_o and not faltan_p:
            break
        if intento == 2:
            if errores:
                raise RuntimeError("el juez devolvió un JSON con errores de forma tras dos intentos: "
                                   + "; ".join(errores[:6]))
            break   # solo faltan índices: se completan con «no»
        motivo = "; ".join(errores[:6]) if errores else (f"faltan las oraciones {faltan_o}" if faltan_o else
                                                         f"faltan los puntos clave {faltan_p}")
        mensaje += (f"\n\nAVISO\n\nTu respuesta anterior no fue el JSON pedido: {motivo}. Devuelve solo el JSON, "
                    "con una entrada por oración y por punto clave, sin texto antes ni después.")
    return _normalizar(datos, oraciones, len(puntos), citas_invalidas)


def _bool(valor):
    return str(valor).strip().lower() not in ("0", "false", "no", "nan")


def cargar_preguntas(ruta):
    """preguntas.csv -> {pregunta_id: fila}. Sin el archivo los juicios quedan sin tipo ni puntos."""
    ruta = Path(ruta)
    if not ruta.exists():
        print(f"Aviso: no existe {ruta}; los juicios quedarán sin tipo, sin puntos clave y como respondibles.")
        return {}
    import pandas as pd
    df = pd.read_csv(ruta, dtype=str, keep_default_na=False)
    return {fila["pregunta_id"]: fila for fila in df.to_dict("records")}


def _info_pregunta(preguntas, pregunta_id):
    """La fila de preguntas.csv. En la validación con humanos el id lleva la corrida tras «~»: R017~2."""
    if not preguntas:
        return {}
    pid = str(pregunta_id)
    return preguntas.get(pid) or preguntas.get(pid.split("~", 1)[0], {})


def juzgar_registro(registro, salida, cfg=None, preguntas=None, limite=None):
    """Juzga las líneas del registro y escribe el JSONL. Una pregunta con error no detiene la corrida."""
    filas = [json.loads(linea) for linea in open(registro, encoding="utf-8") if linea.strip()]
    if limite:
        filas = filas[:limite]
    salida = Path(salida)
    salida.parent.mkdir(parents=True, exist_ok=True)
    hechas, errores = 0, 0
    with open(salida, "w", encoding="utf-8") as f:
        for fila in filas:
            pid = fila.get("pregunta_id")
            info = _info_pregunta(preguntas, pid)
            puntos = [p.strip() for p in str(info.get("puntos_clave", "")).split("|") if p.strip()]
            fragmentos = "\n\n".join(fr.get("texto", "") for fr in fila.get("fragmentos", []))
            # Se juzga la respuesta final (la que ve el usuario, con sus etiquetas sin convertir); las citas
            # inválidas del primer intento van aparte: miden al modelo antes de la corrección
            final = "respuesta_cruda_final" in fila
            respuesta = ((fila.get("respuesta_cruda_final") if final else fila.get("respuesta_cruda"))
                         or fila.get("respuesta_final") or "")
            invalidas = fila.get("citas_invalidas_final" if final else "citas_invalidas") or []
            try:
                juicio = juzgar_respuesta(fila.get("pregunta", ""), fragmentos, respuesta, invalidas, puntos, cfg)
            except Exception as error:   # una pregunta no debe tumbar la corrida entera
                errores += 1
                print(f"  ERROR {pid}: {error}")
                continue
            juicio = {"pregunta_id": pid, "tipo": info.get("tipo", ""),
                      "respondible": _bool(info.get("respondible", "1")), **juicio,
                      "primer_intento": {"citas_escritas": len(fila.get("citas_escritas") or []),
                                         "citas_invalidas": len(fila.get("citas_invalidas") or []),
                                         "reintento": bool(fila.get("reintento"))}}
            f.write(json.dumps(juicio, ensure_ascii=False) + "\n")
            hechas += 1
            aviso = f" · sin juicio: {juicio['sin_juicio']}" if juicio["sin_juicio"] else ""
            print(f"  {pid} · {len(juicio['oraciones'])} oraciones{aviso}")
    return hechas, errores


class _RespuestaFalsa:
    """Imita lo que `requests.post` devuelve, sin tocar la red."""

    def __init__(self, contenido):
        self.contenido = contenido

    def raise_for_status(self):
        pass

    def json(self):
        return {"choices": [{"message": {"content": self.contenido}}]}


class _PostFalso:
    """Sustituye `requests.post` y devuelve el guion de respuestas, repitiendo la última."""

    def __init__(self, *contenidos):
        self.cola, self.llamadas = list(contenidos), []

    def __call__(self, url, **opciones):
        self.llamadas.append((url, opciones))
        return _RespuestaFalsa(self.cola.pop(0) if len(self.cola) > 1 else self.cola[0])

    def __enter__(self):
        import sistema.generador as generador
        self._original = generador.requests.post
        generador.requests.post = self
        return self

    def __exit__(self, *exc):
        import sistema.generador as generador
        generador.requests.post = self._original


def _autoprueba():
    import sistema.generador  # noqa: F401  (para que `_PostFalso` parchee el módulo que usa _post_con_reintento)
    sys.path.insert(0, str(Path(__file__).parent))
    import metricas

    ok = 0

    def check(cond, msg):
        nonlocal ok
        assert cond, msg
        ok += 1

    # 1. División en oraciones: etiquetas y abreviaturas
    o = dividir_oraciones("La Corte fijó el plazo [F2, párr. 127]. El párr. 128 lo precisa. "
                          "Caso Baena Vs. Panamá. No. 12 y el art. 8 son la referencia.")
    check(len(o) == 4, "divide en cuatro oraciones sin cortar tras abreviaturas")
    check(o[0] == "La Corte fijó el plazo [F2, párr. 127].", "no corta dentro de una etiqueta de cita")
    check(o[2] == "Caso Baena Vs. Panamá.", "«Vs.» no cierra la oración")
    check(dividir_oraciones("   ") == [], "texto vacío: ninguna oración")
    sobrante = {"rechazo": False, "puntos_clave": [{"i": 1, "cubierto": "si"}],
                "oraciones": [{"i": k, "clase": "general", "necesita_cita": False, "respaldo": "na", "citas": [],
                               "atribucion_erronea": False} for k in (1, 2, 9)]}
    check(_revisar(sobrante, 2, 0) == ([], [], []), "oraciones y puntos clave que no existen se descartan sin error")
    check(_revisar({**sobrante, "oraciones": [{"i": "1"}]}, 2, 0)[0][0].startswith("índice de oración inválido"),
          "un índice que no es entero sigue siendo un error de forma")
    check(dividir_oraciones("[F1, párrs. 3 y 5]") == ["[F1, párrs. 3 y 5]"], "una etiqueta con dos párrafos no se parte")

    # 2. Etiquetas del juez y mensaje de usuario
    check(_etiqueta("F2:127") == "F2:127" and _etiqueta("F2, párr. 127") == "F2:127" and _etiqueta("F5") == "F5",
          "normaliza las etiquetas del juez al formato del registro")
    m = mensaje_usuario("¿Pregunta?", "FRAGMENTO UNO", ["Oración [F1, párr. 4]."], ["punto uno"])
    pos = [m.index(s) for s in ("PREGUNTA", "FRAGMENTOS", "RESPUESTA", "PUNTOS CLAVE")]
    check(pos == sorted(pos) and "[1] Oración [F1, párr. 4]." in m,
          "cuatro secciones en orden y etiquetas de la respuesta intactas")

    # 3. JSON válido: una llamada, citas validadas por el código y lectura por metricas.py
    respuesta = "La Corte sostuvo X [F1, párr. 5]. Además citó mal [F9, párr. 3]."
    valido = json.dumps({
        "rechazo": False,
        "oraciones": [
            {"i": 1, "clase": "jurisprudencial", "necesita_cita": True, "respaldo": "si",
             "citas": [{"etiqueta": "F1:5", "respalda": "si"}], "atribucion_erronea": False},
            {"i": 2, "clase": "jurisprudencial", "necesita_cita": True, "respaldo": "parcial",
             "citas": [{"etiqueta": "F9:3", "respalda": "no"}], "atribucion_erronea": False}],
        "puntos_clave": [{"i": 1, "cubierto": "si"}, {"i": 2, "cubierto": "no"}]}, ensure_ascii=False)
    cfg = JuezConfig(url="http://juez.falso/v1", modelo="juez-falso", clave="secreta", temperatura=0.0,
                     max_tokens=123)
    with _PostFalso(valido) as post:
        juicio = juzgar_respuesta("¿Qué dijo?", "FRAGMENTOS", respuesta, ["F9:3"], ["punto uno", "punto dos"], cfg)
    check(len(post.llamadas) == 1, "una llamada por respuesta")
    url, opciones = post.llamadas[0]
    check(url == "http://juez.falso/v1/chat/completions", "llama a {RAG_JUEZ_URL}/chat/completions")
    check(opciones["json"]["model"] == "juez-falso" and opciones["json"]["temperature"] == 0.0
          and opciones["json"]["max_tokens"] == 123, "cuerpo con modelo, temperatura 0 y tope de tokens del juez")
    check(opciones["headers"] == {"Authorization": "Bearer secreta"}, "cabecera con RAG_JUEZ_CLAVE")
    check(opciones["json"]["messages"][0]["content"] == PROMPT, "el prompt de sistema es prompts/juez.txt")
    check(juicio["oraciones"][0]["citas"] == [{"etiqueta": "F1:5", "valida": True, "respalda": "si"}],
          "cita válida con el respaldo del juez")
    check(juicio["oraciones"][1]["citas"] == [{"etiqueta": "F9:3", "valida": False}],
          "cita inválida sin respaldo y con valida=false")
    check(juicio["puntos_clave"] == [{"i": 1, "cubierto": "si"}, {"i": 2, "cubierto": "no"}],
          "los puntos clave conservan el orden del juez")
    met = metricas.metricas_pregunta({**juicio, "respondible": True})
    check(abs(met["citas_invalidas"] - 0.5) < 1e-9 and met["pertinencia_exhaustividad"] == 0.5,
          "metricas.py lee los juicios: citas inválidas y pertinencia")
    check(set(juicio) >= {"rechazo", "oraciones", "puntos_clave", "sin_juicio"}, "el juicio trae los campos de §5")

    # 4. JSON roto: un reintento (también si viene con vallas ```json)
    with _PostFalso("Lo siento, no puedo.", "```json\n" + valido + "\n```") as post:
        juicio = juzgar_respuesta("¿Qué dijo?", "FRAGMENTOS", respuesta, ["F9:3"], ["punto uno", "punto dos"], cfg)
    check(len(post.llamadas) == 2 and juicio["rechazo"] is False, "JSON roto: reintenta una vez y acepta el segundo")
    check("AVISO" in post.llamadas[1][1]["json"]["messages"][1]["content"], "el reintento dice qué falló")

    # 5. Oración sin juicio: se reintenta y, si vuelve a faltar, cuenta como no respaldada
    solo_una = json.dumps({
        "rechazo": False,
        "oraciones": [{"i": 1, "clase": "jurisprudencial", "necesita_cita": True, "respaldo": "si",
                       "citas": [{"etiqueta": "F1:5", "respalda": "si"}], "atribucion_erronea": False}],
        "puntos_clave": [{"i": 1, "cubierto": "no"}]}, ensure_ascii=False)
    with _PostFalso(solo_una) as post:
        juicio = juzgar_respuesta("¿Qué dijo?", "FRAGMENTOS", respuesta, ["F9:3"], ["punto uno"], cfg)
    check(len(post.llamadas) == 2, "una oración sin juicio dispara el reintento")
    check(juicio["sin_juicio"] == [2] and juicio["oraciones"][1]["respaldo"] == "no"
          and juicio["oraciones"][1]["necesita_cita"] is True, "la oración omitida cuenta como no respaldada")

    # 6. Forma inválida tras dos intentos y respuesta vacía
    roto = json.dumps({"rechazo": "no", "oraciones": [], "puntos_clave": []})
    with _PostFalso(roto):
        try:
            juzgar_respuesta("¿Qué dijo?", "FRAGMENTOS", "Una oración.", [], [], cfg)
            check(False, "debía fallar con un JSON de forma inválida")
        except RuntimeError as error:
            check("rechazo" in str(error), "JSON con forma inválida tras dos intentos: error claro")
    with _PostFalso(valido) as post:
        juicio = juzgar_respuesta("¿?", "", "", [], ["p1", "p2"], cfg)
    check(not post.llamadas and juicio["rechazo"] is True
          and [p["cubierto"] for p in juicio["puntos_clave"]] == ["no", "no"],
          "respuesta vacía: abstención sin llamar al juez y puntos clave en «no»")
    try:
        juzgar_respuesta("¿?", "", "Una oración.", [], [], JuezConfig(modelo=""))
        check(False, "sin RAG_JUEZ_MODELO debía fallar")
    except RuntimeError as error:
        check("RAG_JUEZ_MODELO" in str(error), "sin modelo del juez el error lo nombra")

    # 7. Variables propias del juez y lectura de preguntas.csv
    previas = {k: os.environ.get(k) for k in ("RAG_JUEZ_URL", "RAG_JUEZ_MODELO", "RAG_JUEZ_CLAVE")}
    os.environ.update(RAG_JUEZ_URL="http://otro/v1", RAG_JUEZ_MODELO="juez-2", RAG_JUEZ_CLAVE="otra")
    try:
        leida = JuezConfig()
    finally:
        for k, v in previas.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    check(leida.url == "http://otro/v1" and leida.modelo == "juez-2" and leida.clave == "otra"
          and leida.temperatura == 0.0, "el juez lee sus propias variables RAG_JUEZ_*")
    check(_bool("0") is False and _bool("1") is True and _bool("") is True,
          "«respondible» de preguntas.csv se lee como booleano")

    # 8. Del registro al JSONL de juicios (formato de §5)
    import tempfile
    with tempfile.TemporaryDirectory() as carpeta:
        carpeta = Path(carpeta)
        (carpeta / "preguntas.csv").write_text(
            "pregunta_id,tipo,pregunta,respondible,puntos_clave\n"
            "R001,doctrinal_c,¿Qué dijo?,0,punto uno | punto dos\n", encoding="utf-8")
        linea = {"pregunta_id": "R001", "pregunta": "¿Qué dijo?", "fragmentos": [{"texto": "[F1] Fragmento"}],
                 "respuesta_cruda": respuesta, "respuesta_final": "La Corte sostuvo X [1].",
                 "citas_invalidas": ["F9:3"]}
        (carpeta / "registro.jsonl").write_text(json.dumps(linea, ensure_ascii=False) + "\n", encoding="utf-8")
        with _PostFalso(valido):
            hechas, errores = juzgar_registro(carpeta / "registro.jsonl", carpeta / "juicios.jsonl", cfg,
                                              cargar_preguntas(carpeta / "preguntas.csv"))
        fila = json.loads((carpeta / "juicios.jsonl").read_text(encoding="utf-8").strip())
        # Con reintento: se juzga la respuesta final; el primer intento queda solo como recuento
        linea.update({"respuesta_cruda": "Algo inventado [F7, párr. 1].", "respuesta_cruda_final": respuesta,
                      "citas_invalidas_final": ["F9:3"], "citas_escritas": ["F7:1"], "citas_invalidas": ["F7:1"],
                      "reintento": True})
        (carpeta / "registro.jsonl").write_text(json.dumps(linea, ensure_ascii=False) + "\n", encoding="utf-8")
        with _PostFalso(valido):
            juzgar_registro(carpeta / "registro.jsonl", carpeta / "juicios2.jsonl", cfg,
                            cargar_preguntas(carpeta / "preguntas.csv"))
        fila2 = json.loads((carpeta / "juicios2.jsonl").read_text(encoding="utf-8").strip())
    check(fila2["oraciones"] == fila["oraciones"] and fila2["primer_intento"] == {
          "citas_escritas": 1, "citas_invalidas": 1, "reintento": True},
          "con reintento se juzga la respuesta final; las citas inválidas del primer intento van en primer_intento")
    check(hechas == 1 and errores == 0, "juzgar_registro escribe una línea por pregunta")
    check(fila["pregunta_id"] == "R001" and fila["tipo"] == "doctrinal_c" and fila["respondible"] is False,
          "el juicio lleva pregunta_id, tipo y respondible de preguntas.csv")
    check(fila["oraciones"][1]["citas"] == [{"etiqueta": "F9:3", "valida": False}],
          "el JSONL escrito conserva las citas inválidas sin respaldo")

    print(f"\nOK: {ok} comprobaciones")


def main():
    parser = argparse.ArgumentParser(description="Juez LLM de las respuestas del RAG.")
    parser.add_argument("--autoprueba", action="store_true", help="pruebas con un juez falso, sin red")
    parser.add_argument("--registro", help="registro.jsonl de entrada (por defecto, el de sistema.config)")
    parser.add_argument("--preguntas", default=str(Path(__file__).parent / "preguntas.csv"),
                        help="CSV con tipo, respondible y puntos_clave (por defecto, evaluacion/rag/preguntas.csv)")
    parser.add_argument("--corrida", help="nombre de la corrida para juicios_<corrida>.jsonl")
    parser.add_argument("--limite", type=int, help="número de preguntas a juzgar")
    args = parser.parse_args()
    if args.autoprueba:
        _autoprueba()
        return

    from sistema.config import Config
    config = Config()
    registro = Path(args.registro) if args.registro else config.registro
    if not registro.exists():
        sys.exit(f"No existe el registro {registro}: primero hay que generar respuestas (`python -m sistema`).")
    corrida = args.corrida or datetime.now().strftime("%Y%m%d-%H%M%S")
    salida = config.base / "procesado" / "rag" / f"juicios_{corrida}.jsonl"
    cfg = JuezConfig()
    print(f"Juez {cfg.modelo or '(falta RAG_JUEZ_MODELO)'} · registro {registro}")
    hechas, errores = juzgar_registro(registro, salida, cfg, cargar_preguntas(args.preguntas), args.limite)
    print(f"OK: {hechas} juicios en {salida}" + (f" · {errores} con error" if errores else ""))
    if errores:
        sys.exit(1)


if __name__ == "__main__":
    main()
