"""Métricas de respuesta del RAG a partir de los juicios por oración.

Uso:  python evaluacion/rag/metricas.py                  autoprueba con datos sintéticos
      python evaluacion/rag/metricas.py juicios.jsonl    tabla de métricas, total y por tipo de pregunta
"""
import json
import sys

import numpy as np

VALOR = {"si": 1.0, "parcial": 0.5, "no": 0.0}
METRICAS = ["fidelidad", "citas_invalidas", "exactitud_citas", "pertinencia_exhaustividad", "pertinencia_precision",
            "atribucion_erronea", "cobertura", "rechazo_indebido"]


def _razon(num, den):
    return num / den if den else None


def metricas_pregunta(j):
    """Métricas de una respuesta. None cuando la métrica no aplica (denominador 0 o pregunta de otro tipo)."""
    m = dict.fromkeys(METRICAS)
    if j["respondible"]:
        m["rechazo_indebido"] = float(j["rechazo"])
        puntos = j.get("puntos_clave", [])
        # Si el sistema se abstuvo ante una pregunta respondible, no cubrió nada
        m["cobertura"] = _razon(0.0 if j["rechazo"] else sum(VALOR[p["cubierto"]] for p in puntos), len(puntos))
    if j["rechazo"]:
        return m

    oraciones = j["oraciones"]
    verificables = [o for o in oraciones if o["respaldo"] != "na"]
    citas = [c for o in oraciones for c in o["citas"]]
    validas = [c for c in citas if c["valida"]]
    con_cita = [o for o in oraciones if any(c["valida"] for c in o["citas"])]
    necesitan = [o for o in oraciones if o["necesita_cita"]]

    m["fidelidad"] = _razon(sum(VALOR[o["respaldo"]] for o in verificables), len(verificables))
    m["atribucion_erronea"] = _razon(sum(o["atribucion_erronea"] for o in verificables), len(verificables))
    m["citas_invalidas"] = _razon(len(citas) - len(validas), len(citas))
    m["exactitud_citas"] = _razon(sum(VALOR[c["respalda"]] for c in validas), len(validas))
    m["pertinencia_exhaustividad"] = _razon(sum(o in con_cita for o in necesitan), len(necesitan))
    m["pertinencia_precision"] = _razon(sum(o["necesita_cita"] for o in con_cita), len(con_cita))
    return m


def rechazo(juicios):
    """Precisión, exhaustividad y F1 de la abstención; la clase positiva es «no respondible»."""
    vp = sum(j["rechazo"] and not j["respondible"] for j in juicios)
    p = _razon(vp, sum(j["rechazo"] for j in juicios))
    r = _razon(vp, sum(not j["respondible"] for j in juicios))
    f1 = None if p is None or r is None else (2 * p * r / (p + r) if p + r else 0.0)
    return {"rechazo_precision": p, "rechazo_exhaustividad": r, "rechazo_f1": f1}


def ic_bootstrap(valores, n=1000, semilla=42):
    """Intervalo del 95 % remuestreando preguntas."""
    v = np.asarray(valores, float)
    medias = v[np.random.default_rng(semilla).integers(0, len(v), (n, len(v)))].mean(1)
    return float(np.percentile(medias, 2.5)), float(np.percentile(medias, 97.5))


def resumir(juicios):
    """Media entre preguntas de cada métrica, con el número de preguntas en que aplica y su intervalo."""
    por_pregunta = [metricas_pregunta(j) for j in juicios]
    tabla = {}
    for nombre in METRICAS:
        v = [m[nombre] for m in por_pregunta if m[nombre] is not None]
        if v:
            tabla[nombre] = {"media": float(np.mean(v)), "n": len(v), "ic95": ic_bootstrap(v)}
    for nombre, valor in rechazo(juicios).items():
        if valor is not None:
            tabla[nombre] = {"media": valor, "n": len(juicios), "ic95": None}
    return tabla


def imprimir(titulo, tabla):
    print(f"\n{titulo}")
    for nombre, t in tabla.items():
        ic = f"[{t['ic95'][0]:.2f}; {t['ic95'][1]:.2f}]" if t["ic95"] else ""
        print(f"  {nombre:<28}{t['media']:.2f}  n={t['n']:<4}{ic}".replace(".", ","))


def _autoprueba():
    ok = 0

    def check(cond, msg):
        nonlocal ok
        assert cond, msg
        ok += 1

    def oracion(necesita, respaldo, citas=(), atribucion=False):
        return {"necesita_cita": necesita, "respaldo": respaldo, "atribucion_erronea": atribucion,
                "citas": [{"valida": v, **({"respalda": r} if v else {})} for v, r in citas]}

    # Respuesta con 4 oraciones: bien citada; sin cita aunque la necesita; general citada de más; meta
    r1 = {"respondible": True, "rechazo": False,
          "oraciones": [oracion(True, "si", [(True, "si"), (False, None)]),
                        oracion(True, "parcial", atribucion=True),
                        oracion(False, "na", [(True, "no")]),
                        oracion(False, "na")],
          "puntos_clave": [{"cubierto": "si"}, {"cubierto": "parcial"}, {"cubierto": "no"}, {"cubierto": "no"}]}
    m = metricas_pregunta(r1)
    check(m["fidelidad"] == 0.75, "fidelidad: (1 + 0,5) / 2 oraciones verificables")
    check(m["atribucion_erronea"] == 0.5, "atribución errónea: 1 de 2 verificables")
    check(abs(m["citas_invalidas"] - 1 / 3) < 1e-9, "citas inválidas: 1 de 3 escritas")
    check(m["exactitud_citas"] == 0.5, "exactitud: (1 + 0) / 2 citas válidas")
    check(m["pertinencia_exhaustividad"] == 0.5, "exhaustividad: 1 de 2 oraciones que necesitan cita la tiene")
    check(m["pertinencia_precision"] == 0.5, "precisión: 1 de 2 oraciones con cita la necesitaba")
    check(m["cobertura"] == 0.375 and m["rechazo_indebido"] == 0, "cobertura: 1,5 de 4 puntos clave")

    # Respuesta general sin citas: no la penaliza ninguna métrica de citas
    r2 = {"respondible": True, "rechazo": False, "oraciones": [oracion(False, "na"), oracion(False, "na")],
          "puntos_clave": [{"cubierto": "si"}]}
    m = metricas_pregunta(r2)
    check(m["fidelidad"] is None and m["pertinencia_exhaustividad"] is None and m["exactitud_citas"] is None,
          "respuesta general sin citas: las métricas de citas no aplican")
    check(m["cobertura"] == 1, "respuesta general: cobertura completa")

    # Una cita inválida no cuenta como «tiene cita»
    r3 = {"respondible": True, "rechazo": False, "oraciones": [oracion(True, "no", [(False, None)])], "puntos_clave": []}
    m = metricas_pregunta(r3)
    check(m["pertinencia_exhaustividad"] == 0 and m["citas_invalidas"] == 1 and m["exactitud_citas"] is None,
          "cita inválida: no cubre la oración")
    check(m["cobertura"] is None, "sin puntos clave: la cobertura no aplica")

    # Abstenciones
    r4 = {"respondible": True, "rechazo": True, "oraciones": [], "puntos_clave": [{"cubierto": "no"}]}
    r5 = {"respondible": False, "rechazo": True, "oraciones": []}
    r6 = {"respondible": False, "rechazo": False, "oraciones": [oracion(True, "no")]}
    m = metricas_pregunta(r4)
    check(m["rechazo_indebido"] == 1 and m["cobertura"] == 0 and m["fidelidad"] is None, "rechazo indebido: cobertura 0")
    check(metricas_pregunta(r5) == dict.fromkeys(METRICAS), "no respondible rechazada: solo cuenta en el rechazo")
    check(metricas_pregunta(r6)["fidelidad"] == 0, "no respondible contestada: su fidelidad sí cuenta")
    rz = rechazo([r1, r2, r4, r5, r6])
    check(rz == {"rechazo_precision": 0.5, "rechazo_exhaustividad": 0.5, "rechazo_f1": 0.5}, "rechazo: P, R y F1")
    check(rechazo([r1])["rechazo_f1"] is None, "rechazo sin preguntas no respondibles: no aplica")

    t = resumir([r1, r2, r3, r4, r5, r6])
    check(t["fidelidad"]["n"] == 3 and abs(t["fidelidad"]["media"] - 0.25) < 1e-9, "resumen: media entre preguntas")
    check(t["cobertura"]["n"] == 3 and t["rechazo_indebido"]["media"] == 0.25, "resumen: solo las preguntas donde aplica")
    lo, hi = t["fidelidad"]["ic95"]
    check(0 <= lo <= t["fidelidad"]["media"] <= hi <= 1, "intervalo por bootstrap alrededor de la media")
    check(ic_bootstrap([0.5, 0.5]) == (0.5, 0.5), "bootstrap de valores iguales")
    print(f"\nOK: {ok} comprobaciones")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        _autoprueba()
    else:
        juicios = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
        imprimir(f"Total ({len(juicios)} preguntas)", resumir(juicios))
        for tipo in sorted({j.get("tipo", "") for j in juicios} - {""}):
            grupo = [j for j in juicios if j.get("tipo") == tipo]
            imprimir(f"{tipo} ({len(grupo)})", resumir(grupo))
