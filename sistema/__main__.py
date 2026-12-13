"""Línea de comandos: python -m sistema "¿Qué ha dicho la Corte sobre el plazo razonable?" --estado perú --anio-min 2010

Necesita CORTEIDH_BASE y un servidor del LLM (RAG_LLM_URL, RAG_LLM_MODELO).
"""
import argparse
import sys

from .config import Config
from .recuperador import Recuperador
from .responder import responder
from .tipos import Respuesta


def texto_salida(r: Respuesta) -> str:
    """La respuesta como se imprime: texto, fuentes, evidencia débil y advertencias."""
    partes = [r.respuesta]
    if r.citas:
        partes.append("Fuentes\n" + "\n".join(f"[{c.n}] {c.referencia}" for c in r.citas))
    if r.evidencia == "debil":
        partes.append("Aviso: la evidencia recuperada es débil; la respuesta puede no estar respaldada.")
    partes += [f"Advertencia: {a}" for a in r.advertencias]
    return "\n\n".join(partes)


def main(argv=None):
    a = argparse.ArgumentParser(prog="python -m sistema", description="Pregunta al RAG de la Corte IDH.")
    a.add_argument("pregunta")
    a.add_argument("--estado")
    a.add_argument("--anio-min", type=int)
    a.add_argument("--anio-max", type=int)
    a.add_argument("--tipo-sentencia")
    a.add_argument("--articulo", type=int, help="número de la Convención Americana, p. ej. 8")
    a.add_argument("--seccion", help="una de las 7 clases de sistema/secciones.py, p. ej. Fondo")
    a.add_argument("--tema", type=int, help="tema no supervisado (temas/nombres_temas.csv), p. ej. 17 = plazo razonable")
    args = vars(a.parse_args(argv))
    pregunta = args.pop("pregunta")
    filtros = {k: v for k, v in args.items() if v is not None}
    sys.stdout.reconfigure(encoding="utf-8")
    config = Config()
    print("Cargando el índice (cerca de un minuto)…", file=sys.stderr)
    print(texto_salida(responder(pregunta, Recuperador(config), config, **filtros)))


if __name__ == "__main__":
    main()
