"""Generador: arma el prompt y llama a un servidor de chat compatible con OpenAI."""
from pathlib import Path

import requests

PROMPT_SISTEMA = (Path(__file__).parent / "prompts" / "sistema.txt").read_text(encoding="utf-8")

TIEMPO_ESPERA = 300   # cargar qwen2.5:14b tarda ~78 s y una respuesta larga ~85 s más


class Salida(str):
    """El texto de la respuesta, con lo que informó el servidor: `uso` (tokens de `usage`) y `fin`
    (`finish_reason`; "length" = cortada por el tope de tokens). Se comporta como un str: los generadores falsos
    de las pruebas pueden devolver un str normal y quien lo lea usa getattr(salida, "uso", None)."""
    uso = None
    fin = None


def mensajes(pregunta, contexto, aviso=None):
    """Mensajes del chat. `aviso` añade una nota al modelo (evidencia débil, corrección de citas en el reintento)."""
    usuario = f"FRAGMENTOS\n\n{contexto}\n\nPREGUNTA\n\n{pregunta}"
    if aviso:
        usuario += f"\n\nAVISO\n\n{aviso}"
    return [{"role": "system", "content": PROMPT_SISTEMA}, {"role": "user", "content": usuario}]


def _post_con_reintento(url, cuerpo, cabeceras):
    """POST con un solo reintento si falla la conexión o se agota el tiempo."""
    for intento in (1, 2):
        try:
            return requests.post(url, json=cuerpo, headers=cabeceras, timeout=TIEMPO_ESPERA)
        except (requests.ConnectionError, requests.Timeout) as error:
            if intento == 2:
                raise RuntimeError(
                    f"no se pudo conectar con el servidor del LLM en {url} tras dos intentos ({error}). "
                    "Revise que Ollama esté corriendo y que la variable RAG_LLM_URL apunte al servidor correcto."
                ) from error


def generar(pregunta, contexto, config, aviso=None):
    """POST {config.llm_url}/chat/completions con `requests`; devuelve el texto de la respuesta (una Salida)."""
    url = f"{config.llm_url}/chat/completions"
    cuerpo = {
        "model": config.llm_modelo,
        "messages": mensajes(pregunta, contexto, aviso),
        "temperature": config.llm_temperatura,
        "max_tokens": config.llm_max_tokens,
    }
    cabeceras = {}
    if config.llm_clave:
        cabeceras["Authorization"] = f"Bearer {config.llm_clave}"
    respuesta = _post_con_reintento(url, cuerpo, cabeceras)
    respuesta.raise_for_status()          # un error HTTP no se reintenta
    datos = respuesta.json()
    eleccion = datos["choices"][0]
    salida = Salida(eleccion["message"]["content"] or "")
    salida.uso, salida.fin = datos.get("usage") or None, eleccion.get("finish_reason")
    return salida
