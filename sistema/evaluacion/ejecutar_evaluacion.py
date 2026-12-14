"""Evaluación del RAG: preguntas -> respuestas (responder) -> juez (juez.py) -> métricas (metricas.py).

Uso (con CORTEIDH_BASE, el LLM generador y un juez distinto en RAG_JUEZ_*):
    python sistema/evaluacion/ejecutar_evaluacion.py --autoprueba                    # sin GPU, sin LLM, sin red
    python sistema/evaluacion/ejecutar_evaluacion.py --particion desarrollo --limite 5
    python sistema/evaluacion/ejecutar_evaluacion.py --particion desarrollo --modelo qwen2.5:14b
    python sistema/evaluacion/ejecutar_evaluacion.py --particion prueba --confirmar-prueba          # una sola vez

Cada corrida escribe en procesado/rag/: registro_<corrida>.jsonl, juicios_<corrida>.jsonl (juez) y
metricas_<corrida>.json (la tabla de la que salen las cifras). Si se corta, se repite con el mismo --corrida: las
preguntas que ya están en su registro no se vuelven a generar.

particion_preguntas.csv tiene las columnas pregunta_id y particion (desarrollo o prueba).
"""
import argparse
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parents[1]))
sys.path.insert(0, str(AQUI))
import juez                                  # noqa: E402
import metricas                              # noqa: E402
from sistema.config import Config                # noqa: E402

PREGUNTAS = AQUI / "preguntas.csv"
PARTICION = AQUI / "particion_preguntas.csv"
sys.stdout.reconfigure(encoding="utf-8")


class ConfigCorrida(Config):
    """La configuración del RAG con el registro propio de la corrida (config.py no se toca)."""

    def __init__(self, base, registro):
        self.__dict__.update(vars(base))
        self._registro = Path(registro)

    @property
    def registro(self):
        return self._registro


def seleccionar(preguntas, particion_df, particion, limite=None):
    """Las preguntas de la partición. Con --limite se toman turnándose entre tipos, para que 5 no sean del mismo."""
    ids = set(particion_df.loc[particion_df["particion"].eq(particion), "pregunta_id"])
    faltan = ids - set(preguntas["pregunta_id"])
    if not ids or faltan:
        sys.exit(f"particion_preguntas.csv: {len(ids)} preguntas de «{particion}»"
                 + (f"; no están en preguntas.csv: {sorted(faltan)[:5]}" if faltan else ""))
    sel = preguntas[preguntas["pregunta_id"].isin(ids)].sort_values("pregunta_id")
    sel = sel.assign(_turno=sel.groupby("tipo").cumcount()).sort_values(["_turno", "tipo", "pregunta_id"], kind="stable")
    return sel.drop(columns="_turno").head(limite) if limite else sel.drop(columns="_turno")


def comprobar_juez(modelo_juez, modelo_generador):
    """El juez no es el generador, ni DeepSeek (que redactó las preguntas): así el juez no evalúa su propio texto."""
    if not modelo_juez:
        return "falta RAG_JUEZ_MODELO"
    if modelo_juez == modelo_generador:
        return f"el juez ({modelo_juez}) es el mismo modelo que genera"
    if "deepseek" in modelo_juez.lower():
        return f"el juez ({modelo_juez}) es DeepSeek, que redactó las preguntas"
    return None


def ya_respondidas(registro):
    if not Path(registro).exists():
        return set()
    return {json.loads(l)["pregunta_id"] for l in open(registro, encoding="utf-8") if l.strip()}


def generar_respuestas(sel, config, recuperador, responder):
    """Responde las preguntas que faltan en el registro de la corrida. Un error detiene la corrida (se reanuda)."""
    hechas = ya_respondidas(config.registro)
    pendientes = sel[~sel["pregunta_id"].isin(hechas)]
    print(f"Respuestas: {len(sel) - len(pendientes)} ya en el registro, {len(pendientes)} por generar")
    for i, fila in enumerate(pendientes.itertuples(), 1):
        r = responder(fila.pregunta, recuperador, config, pregunta_id=fila.pregunta_id)
        print(f"  {i}/{len(pendientes)} {fila.pregunta_id} · {r.evidencia} · {len(r.citas)} citas")


def resumen(juicios, registro, ids):
    """La tabla de metricas.py más lo que no sale de ella: oraciones sin juicio, primer intento y latencia."""
    lineas = [json.loads(l) for l in open(registro, encoding="utf-8") if l.strip()]
    lineas = [l for l in lineas if l["pregunta_id"] in ids]
    escritas = sum(j["primer_intento"]["citas_escritas"] for j in juicios)
    invalidas = sum(j["primer_intento"]["citas_invalidas"] for j in juicios)
    prompts = [p for l in lineas if (p := (l.get("uso_primer_intento") or {}).get("prompt_tokens"))]
    return {
        "n_preguntas": len(ids), "n_juzgadas": len(juicios),
        "total": metricas.resumir(juicios) if juicios else {},
        "por_tipo": {t: metricas.resumir([j for j in juicios if j.get("tipo") == t])
                     for t in sorted({j.get("tipo", "") for j in juicios} - {""})},
        # El juez puede saltarse oraciones: cuentan como «respaldo: no» y aquí se dice cuántas son
        "oraciones": sum(len(j["oraciones"]) for j in juicios),
        "oraciones_sin_juicio": sum(len(j.get("sin_juicio") or []) for j in juicios),
        # citas_invalidas de la tabla es la respuesta final (tras el reintento); esta es la del primer intento
        "primer_intento": {"citas_escritas": escritas, "citas_invalidas": invalidas,
                           "proporcion_invalidas": invalidas / escritas if escritas else None,
                           "reintentos": sum(j["primer_intento"]["reintento"] for j in juicios)},
        "segundos_media": float(np.mean([l["segundos"] for l in lineas])) if lineas else None,
        # Riesgo R10: tokens del prompt frente a la ventana; respuestas cortadas por el tope
        "tokens_prompt_max": max(prompts) if prompts else None,
        "respuestas_cortadas": sum(l.get("fin_final") == "length" for l in lineas),
    }


def imprimir_resumen(r):
    metricas.imprimir(f"Total ({r['n_juzgadas']} de {r['n_preguntas']} preguntas juzgadas)", r["total"])
    for tipo, tabla in r["por_tipo"].items():
        metricas.imprimir(tipo, tabla)
    p = r["primer_intento"]
    print(f"\nOraciones sin juicio (cuentan como «respaldo: no»): {r['oraciones_sin_juicio']} de {r['oraciones']}")
    if p["proporcion_invalidas"] is not None:
        print(f"Citas inválidas en el primer intento: {p['citas_invalidas']} de {p['citas_escritas']} "
              f"({p['proporcion_invalidas']:.2f}) · reintentos: {p['reintentos']}".replace(".", ","))
    if r["segundos_media"] is not None:
        print(f"Segundos por pregunta (media): {r['segundos_media']:.1f}".replace(".", ","))
    if r.get("tokens_prompt_max"):
        ventana = int(os.environ.get("RAG_LLM_VENTANA", 8192))
        alarma = " · ALARMA R10: supera el 90 % de la ventana" if r["tokens_prompt_max"] > 0.9 * ventana else ""
        print(f"Tokens del prompt (máximo): {r['tokens_prompt_max']} de una ventana de {ventana} "
              f"(RAG_LLM_VENTANA){alarma}")
    if r.get("respuestas_cortadas"):
        print(f"Respuestas cortadas por el tope de tokens: {r['respuestas_cortadas']}")


def evaluar(sel, carpeta, corrida, config, recuperador, responder, cfg_juez, preguntas_dict):
    """Las tres etapas de una corrida; devuelve (resumen, preguntas con error del juez)."""
    carpeta = Path(carpeta)
    config = ConfigCorrida(config, carpeta / f"registro_{corrida}.jsonl")
    generar_respuestas(sel, config, recuperador, responder)

    # El juez lee solo las preguntas de esta selección (un --limite menor no juzga las de una corrida anterior)
    ids = set(sel["pregunta_id"])
    lineas = [l for l in open(config.registro, encoding="utf-8") if l.strip() and json.loads(l)["pregunta_id"] in ids]
    entrada = carpeta / f"registro_{corrida}.seleccion.jsonl"
    entrada.write_text("".join(lineas), encoding="utf-8")
    salida = carpeta / f"juicios_{corrida}.jsonl"
    print(f"Juez {cfg_juez.modelo}:")
    _, errores = juez.juzgar_registro(entrada, salida, cfg_juez, preguntas_dict)
    entrada.unlink()

    juicios = [json.loads(l) for l in open(salida, encoding="utf-8") if l.strip()]
    r = {"corrida": corrida, "modelo": config.llm_modelo, "juez": cfg_juez.modelo, **resumen(juicios, config.registro, ids)}
    (carpeta / f"metricas_{corrida}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    return r, errores


def main():
    a = argparse.ArgumentParser(description="Evaluación del RAG: respuestas, juez y métricas.")
    a.add_argument("--autoprueba", action="store_true", help="flujo completo con un responder y un juez falsos")
    a.add_argument("--particion", choices=["desarrollo", "prueba"])
    a.add_argument("--limite", type=int, help="número de preguntas (turnándose entre tipos)")
    a.add_argument("--modelo", help="modelo generador (por defecto RAG_LLM_MODELO)")
    a.add_argument("--corrida", help="nombre de la corrida; el mismo nombre reanuda una corrida cortada")
    a.add_argument("--confirmar-prueba", action="store_true", help="la partición de prueba se corre una sola vez")
    args = a.parse_args()
    if args.autoprueba:
        return _autoprueba()
    if not args.particion:
        a.error("falta --particion (desarrollo o prueba)")
    if args.particion == "prueba" and not args.confirmar_prueba:
        sys.exit("La partición de prueba se corre una sola vez, con la configuración congelada. "
                 "Si es esa corrida, añade --confirmar-prueba.")
    for ruta in (PREGUNTAS, PARTICION):
        if not ruta.exists():
            sys.exit(f"No existe {ruta.name}: correr sistema/evaluacion/preparar_preguntas.py.")

    config = Config()
    if args.modelo:
        config.llm_modelo = args.modelo
    cfg_juez = juez.JuezConfig()
    problema = comprobar_juez(cfg_juez.modelo, config.llm_modelo)
    if problema or not config.llm_modelo:
        sys.exit(f"Juez no válido: {problema}" if problema else "Falta el modelo generador (RAG_LLM_MODELO o --modelo).")

    preguntas = pd.read_csv(PREGUNTAS, dtype=str, keep_default_na=False)
    sel = seleccionar(preguntas, pd.read_csv(PARTICION, dtype=str), args.particion, args.limite)
    nombre = re.sub(r"[^\w.-]+", "-", config.llm_modelo)
    corrida = args.corrida or f"{args.particion}_{nombre}_{datetime.now():%Y%m%d-%H%M}"
    print(f"Corrida {corrida}: {len(sel)} preguntas de {args.particion} · generador {config.llm_modelo}")
    print(f"(si se corta, repetir con --corrida {corrida})")

    from sistema.recuperador import Recuperador
    from sistema.responder import responder
    r, errores = evaluar(sel, config.base / "procesado" / "rag", corrida, config, Recuperador(config), responder,
                         cfg_juez, juez.cargar_preguntas(PREGUNTAS))
    imprimir_resumen(r)
    print(f"\nTabla guardada en procesado/rag/metricas_{corrida}.json")
    if errores:
        sys.exit(f"{errores} preguntas sin juicio por error del juez: repetir con --corrida {corrida}")


def _autoprueba():
    import tempfile
    from types import SimpleNamespace
    import sistema.generador  # noqa: F401  (para que juez._PostFalso parchee el módulo que llama al servidor)

    ok = 0

    def check(cond, msg):
        nonlocal ok
        assert cond, msg
        ok += 1

    tipos = ["doctrinal_c"] * 4 + ["caso"] * 2 + ["no_respondible"] * 2
    preguntas = pd.DataFrame({"pregunta_id": [f"R{i:03d}" for i in range(1, 9)], "tipo": tipos,
                              "pregunta": [f"¿Pregunta {i}?" for i in range(1, 9)],
                              "respondible": ["1"] * 6 + ["0"] * 2, "puntos_clave": ["uno | dos"] * 6 + [""] * 2})
    particion = pd.DataFrame({"pregunta_id": preguntas["pregunta_id"],
                              "particion": ["desarrollo", "prueba"] * 4})

    # 1. Selección: solo la partición pedida y, con límite, turnándose entre tipos
    sel = seleccionar(preguntas, particion, "desarrollo")
    check(sorted(sel["pregunta_id"]) == ["R001", "R003", "R005", "R007"], "solo las preguntas de la partición")
    sel3 = seleccionar(preguntas, particion, "desarrollo", limite=3)
    check(sorted(sel3["tipo"]) == ["caso", "doctrinal_c", "no_respondible"], "con --limite, una de cada tipo primero")
    try:
        seleccionar(preguntas, pd.DataFrame({"pregunta_id": ["R999"], "particion": ["desarrollo"]}), "desarrollo")
        check(False, "")
    except SystemExit:
        check(True, "un id de la partición que no está en preguntas.csv detiene la corrida")

    # 2. El juez no puede ser el generador ni DeepSeek
    check(comprobar_juez("juez-x", "gen-y") is None, "juez distinto del generador: válido")
    check(comprobar_juez("gen-y", "gen-y") and comprobar_juez("deepseek-chat", "gen-y") and comprobar_juez("", "g"),
          "rechaza el mismo modelo, DeepSeek y un juez sin nombre")

    # 3. Flujo completo con un responder falso (escribe su línea de registro) y un juez falso
    llamadas = []

    def responder_falso(pregunta, recuperador, config, pregunta_id=None):
        llamadas.append(pregunta_id)
        reintento = pregunta_id == "R001"
        linea = {"pregunta_id": pregunta_id, "pregunta": pregunta, "fragmentos": [{"texto": "[F1] Texto"}],
                 "respuesta_cruda": "Inventó [F7, párr. 2].", "citas_escritas": ["F7:2"],
                 "citas_invalidas": ["F7:2"] if reintento else [], "reintento": reintento,
                 "respuesta_cruda_final": "Dijo X [F1, párr. 5]. Y además Z.", "citas_invalidas_final": [],
                 "segundos": 2.0, "fin_final": "length" if reintento else "stop",
                 "uso_primer_intento": {"prompt_tokens": 7500 if reintento else 5000}}
        with open(config.registro, "a", encoding="utf-8") as f:
            f.write(json.dumps(linea, ensure_ascii=False) + "\n")
        return SimpleNamespace(evidencia="suficiente", citas=[1])

    # El juez falso omite la segunda oración: debe contarse como sin juicio
    salida_juez = json.dumps({"rechazo": False, "oraciones": [
        {"i": 1, "clase": "jurisprudencial", "necesita_cita": True, "respaldo": "si",
         "citas": [{"etiqueta": "F1:5", "respalda": "si"}], "atribucion_erronea": False}],
        "puntos_clave": [{"i": 1, "cubierto": "si"}, {"i": 2, "cubierto": "parcial"}]})
    cfg_juez = juez.JuezConfig(url="http://juez.falso/v1", modelo="juez-falso")
    config = SimpleNamespace(llm_modelo="gen-falso")
    with tempfile.TemporaryDirectory() as carpeta:
        csv = Path(carpeta) / "preguntas.csv"
        preguntas.to_csv(csv, index=False)
        sel2 = sel[sel["tipo"].ne("no_respondible")]          # el juez falso siempre puntúa dos puntos clave
        with juez._PostFalso(salida_juez):
            r, errores = evaluar(sel2.head(2), carpeta, "t", config, None, responder_falso, cfg_juez,
                                 juez.cargar_preguntas(csv))
        check(llamadas == ["R005", "R001"] and errores == 0, "responde y juzga cada pregunta seleccionada")
        archivos = sorted(p.name for p in Path(carpeta).iterdir())
        check(archivos == ["juicios_t.jsonl", "metricas_t.json", "preguntas.csv", "registro_t.jsonl"],
              "deja registro, juicios y métricas de la corrida (y borra la entrada temporal del juez)")
        check(r["total"]["fidelidad"]["media"] == 0.5 and r["total"]["cobertura"]["media"] == 0.75,
              "la tabla sale de metricas.py (la oración omitida cuenta como «respaldo: no»)")
        check(r["oraciones"] == 4 and r["oraciones_sin_juicio"] == 2, "cuenta las oraciones sin juicio")
        check(r["primer_intento"] == {"citas_escritas": 2, "citas_invalidas": 1, "proporcion_invalidas": 0.5,
                                      "reintentos": 1}, "informa las citas inválidas del primer intento aparte")
        check(r["segundos_media"] == 2.0 and r["modelo"] == "gen-falso" and r["juez"] == "juez-falso",
              "latencia media y modelos de la corrida")
        check(r["tokens_prompt_max"] == 7500 and r["respuestas_cortadas"] == 1,
              "riesgo R10: tokens máximos del prompt y respuestas cortadas por el tope")
        guardado = json.loads((Path(carpeta) / "metricas_t.json").read_text(encoding="utf-8"))
        check(guardado["total"]["fidelidad"]["media"] == 0.5, "metricas_<corrida>.json guarda la tabla")

        # 4. Reanudar: con el mismo nombre no se regeneran las que ya están; un límite menor no juzga de más
        llamadas.clear()
        with juez._PostFalso(salida_juez):
            r, _ = evaluar(sel2.head(3), carpeta, "t", config, None, responder_falso, cfg_juez,
                           juez.cargar_preguntas(csv))
        check(llamadas == ["R003"] and r["n_juzgadas"] == 3, "al reanudar solo genera las que faltan")
        with juez._PostFalso(salida_juez):
            r, _ = evaluar(sel2.head(1), carpeta, "t", config, None, responder_falso, cfg_juez,
                           juez.cargar_preguntas(csv))
        check(r["n_juzgadas"] == 1 and r["n_preguntas"] == 1, "solo juzga las preguntas seleccionadas")

        # 5. Un error del juez no tumba la corrida: se cuenta y se informa
        with juez._PostFalso("no es JSON"):
            r, errores = evaluar(sel2.head(2), carpeta, "t", config, None, responder_falso, cfg_juez,
                                 juez.cargar_preguntas(csv))
        check(errores == 2 and r["n_juzgadas"] == 0 and r["total"] == {}, "errores del juez contados, sin tabla")

    print(f"\nOK: {ok} comprobaciones")


if __name__ == "__main__":
    main()
