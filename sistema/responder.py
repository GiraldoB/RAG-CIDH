"""Flujo completo de una pregunta.

candidatos -> reordenador (si está activo) -> compuerta de evidencia -> contexto -> generación ->
validación de citas (un reintento) -> formato -> registro en procesado/rag/registro.jsonl.
"""
import json
import time

from . import citas, generador
from .contexto import construir_contexto, formatear_contexto, formatear_fragmento
from .tipos import Respuesta

AVISO_DEBIL = ("La evidencia recuperada es débil: es posible que los fragmentos no respondan la pregunta. "
               "Si no bastan, dilo con claridad (regla 4) y explica qué sí encontraste.")
SIN_CANDIDATOS = "No encontré fragmentos de sentencias con esos filtros. Pruebe con menos filtros o con otras palabras."
_reordenadores = {}   # un modelo por proceso: se carga en la primera pregunta que lo usa


def _aviso_correccion(invalidas, fuera):
    partes = []
    if invalidas:
        partes.append("citó fragmentos o párrafos que no aparecen en los FRAGMENTOS (" + ", ".join(invalidas) + ")")
    if fuera:
        partes.append("nombró casos que no están en los FRAGMENTOS (" + "; ".join(fuera) + ")")
    return ("Tu respuesta anterior " + " y ".join(partes) + ". Escribe de nuevo la respuesta completa: cita solo "
            "fragmentos y párrafos que aparecen arriba y no nombres casos que no estén en ellos.")


def _intento(pregunta, ctx, frs, config, generar, aviso):
    salida = generar(pregunta, ctx, config, aviso=aviso)
    cruda = citas.separar(salida.strip())   # el registro y el juez ven las etiquetas ya separadas
    texto, lista, escritas, invalidas = citas.formatear(cruda, frs)
    return {"cruda": cruda, "texto": texto, "citas": lista, "escritas": escritas, "invalidas": invalidas,
            "fuera": citas.menciones_sin_respaldo(cruda, frs),
            "uso": getattr(salida, "uso", None), "fin": getattr(salida, "fin", None)}


def _registrar(config, linea):
    config.registro.parent.mkdir(parents=True, exist_ok=True)
    with open(config.registro, "a", encoding="utf-8") as f:
        f.write(json.dumps(linea, ensure_ascii=False) + "\n")


def responder(pregunta, recuperador, config, generar=None, pregunta_id=None, registrar=True, **filtros) -> Respuesta:
    """Responde una pregunta y la deja en el registro.

    recuperador: sistema.recuperador.Recuperador (o uno falso con candidatos, diversificar, parrafos y corpus).
    generar: sustituible en las pruebas; por defecto generador.generar.
    pregunta_id: identificador de la evaluación (R017…); None para preguntas sueltas.
    filtros: los de Recuperador.candidatos (estado, anio_min, anio_max, tipo_sentencia, articulo, seccion).
    """
    generar = generar or generador.generar
    t0 = time.perf_counter()
    cand = recuperador.candidatos(pregunta, n=config.n_candidatos, **filtros)
    if config.reordenador and len(cand):
        from .reordenador import Reordenador
        ro = _reordenadores.setdefault(config.reordenador, Reordenador(config.reordenador))
        cand = ro.reordenar(pregunta, cand)

    coseno_max = float(cand["coseno"].max()) if len(cand) else None
    debil = coseno_max is None or (config.umbral_evidencia > 0 and coseno_max < config.umbral_evidencia)
    evidencia = "debil" if debil else "suficiente"

    frs, primero, final = [], None, None
    if len(cand):
        frs = construir_contexto(cand, recuperador.parrafos, recuperador.corpus, k=config.k_fragmentos,
                                 max_por_caso=config.max_por_caso, max_tokens=config.contexto_max_tokens,
                                 diversificar=recuperador.diversificar)
        ctx = formatear_contexto(frs)
        aviso = AVISO_DEBIL if debil else None
        primero = final = _intento(pregunta, ctx, frs, config, generar, aviso)
        if primero["invalidas"] or primero["fuera"]:
            correccion = _aviso_correccion(primero["invalidas"], primero["fuera"])
            final = _intento(pregunta, ctx, frs, config, generar, f"{aviso}\n\n{correccion}" if aviso else correccion)

    advertencias = []
    if final is None:
        texto, lista = SIN_CANDIDATOS, []
    else:
        texto, lista = final["texto"], final["citas"]
        if final["invalidas"]:
            n = len(final["invalidas"])
            advertencias.append(("Se quitó 1 cita que no correspondía" if n == 1 else
                                 f"Se quitaron {n} citas que no correspondían") + " a los fragmentos recuperados.")
        if final["fuera"]:
            advertencias.append("La respuesta nombra casos que no están entre los fragmentos recuperados ("
                                + "; ".join(final["fuera"]) + "): pueden venir de la memoria del modelo; verifíquelos.")
        if final["fin"] == "length":
            advertencias.append(f"La respuesta llegó al tope de {config.llm_max_tokens} tokens y puede estar "
                                "incompleta (RAG_LLM_MAX_TOKENS).")
    respuesta = Respuesta(texto, lista, frs, evidencia, advertencias, config.llm_modelo)

    if registrar:
        _registrar(config, {
            "pregunta_id": pregunta_id, "pregunta": pregunta, "filtros": filtros, "modelo": config.llm_modelo,
            "config": {"k": config.k_fragmentos, "max_por_caso": config.max_por_caso,
                       "max_tokens": config.contexto_max_tokens, "n_candidatos": config.n_candidatos,
                       "umbral_evidencia": config.umbral_evidencia, "reordenador": config.reordenador,
                       "temperatura": config.llm_temperatura, "max_tokens_respuesta": config.llm_max_tokens},
            "candidatos": cand["chunk_id"].tolist(), "coseno_max": coseno_max, "evidencia": evidencia,
            "fragmentos": [{"f": fr.f, "doc_id": fr.doc_id, "chunk_id": fr.chunk_id, "parrafos": sorted(fr.numeros),
                            "texto": formatear_fragmento(fr)} for fr in frs],
            # citas_escritas y citas_invalidas son del primer intento: la métrica de citas inválidas mide al modelo
            # antes de la validación
            "respuesta_cruda": primero["cruda"] if primero else None,
            "citas_escritas": primero["escritas"] if primero else [],
            "citas_invalidas": primero["invalidas"] if primero else [],
            "menciones_sin_respaldo": primero["fuera"] if primero else [],
            "reintento": final is not primero,
            "respuesta_cruda_final": final["cruda"] if final else None,
            "citas_invalidas_final": final["invalidas"] if final else [],
            "respuesta_final": texto, "citas": [{"n": c.n, "doc_id": c.doc_id, "parrafo": c.parrafo} for c in lista],
            # Tokens que informó el servidor (None si no los da) y por qué terminó la respuesta final
            "uso_primer_intento": primero["uso"] if primero else None,
            "uso_final": final["uso"] if final and final is not primero else None,
            "fin_final": final["fin"] if final else None,
            "advertencias": advertencias, "segundos": round(time.perf_counter() - t0, 2)})
    return respuesta
