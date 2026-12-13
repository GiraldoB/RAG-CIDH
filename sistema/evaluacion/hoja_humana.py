"""Validación del juez con personas: una muestra de citas de una corrida, para que un integrante decida a mano si el
párrafo citado respalda la oración. Después se compara con lo que dijo el juez (acuerdo y kappa de Cohen).

Uso:
    python sistema/evaluacion/hoja_humana.py generar desarrollo_qwen     # escribe la hoja (sin la respuesta del juez)
    python sistema/evaluacion/hoja_humana.py comparar desarrollo_qwen    # cuando la hoja está llena
    python sistema/evaluacion/hoja_humana.py --autoprueba

La hoja va a sistema/evaluacion/revision/citas_<corrida>.csv: columnas pregunta, oracion, cita, parrafo y respalda
(vacía: si, parcial o no). Lo que dijo el juez queda aparte en procesado/rag/clave_citas_<corrida>.csv, para que quien
anota no lo vea.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(AQUI.parents[1]))
from juez import citas_de, dividir_oraciones   # noqa: E402

N_MUESTRA, SEMILLA = 40, 42
VALORES = {"si", "parcial", "no"}


def parrafo(fragmentos, etiqueta):
    """Texto del párrafo citado («F3:224») dentro del fragmento formateado del registro; "" si no está."""
    f, _, n = etiqueta.partition(":")
    fr = next((x for x in fragmentos if f"F{x['f']}" == f), None)
    if fr is None:
        return ""
    if not n:
        return fr["texto"]
    m = re.search(rf"^\[(?:párr\.|punto) {n}\] (.*)$", fr["texto"], re.M)
    return m.group(1) if m else ""


def pares(registro, juicios):
    """Una fila por cita válida de cada oración juzgada: lo que ve quien anota y lo que dijo el juez."""
    filas = []
    for j in juicios:
        r = registro[j["pregunta_id"]]
        oraciones = dividir_oraciones(r["respuesta_cruda_final"] or "")
        for o in j["oraciones"]:
            if o["i"] > len(oraciones):
                continue
            texto = oraciones[o["i"] - 1]
            for c in o["citas"]:
                if c["valida"] and c["etiqueta"] in citas_de(texto):
                    filas.append({"pregunta_id": j["pregunta_id"], "pregunta": r["pregunta"], "oracion": texto,
                                  "cita": c["etiqueta"], "parrafo": parrafo(r["fragmentos"], c["etiqueta"]),
                                  "juez": c["respalda"]})
    return pd.DataFrame(filas)


def muestra(df, n=N_MUESTRA, semilla=SEMILLA):
    """n citas al azar (semilla 42), a lo sumo 3 por pregunta para que no domine una sola respuesta."""
    df = df.sample(frac=1, random_state=semilla)
    df = df[df.groupby("pregunta_id").cumcount() < 3]
    return df.head(n).reset_index(drop=True).rename_axis("id").reset_index()


def kappa(a, b):
    """Kappa de Cohen entre dos listas de etiquetas."""
    a, b = np.asarray(a), np.asarray(b)
    clases = sorted(set(a) | set(b))
    po = (a == b).mean()
    pe = sum((a == c).mean() * (b == c).mean() for c in clases)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def comparar(hoja, clave):
    m = hoja[["id", "respalda"]].merge(clave[["id", "juez"]], on="id")
    m["respalda"] = m["respalda"].astype(str).str.strip().str.lower()
    m = m[m["respalda"].isin(VALORES)]
    binario = lambda s: np.where(s == "no", "no", "si")   # ¿respalda al menos en parte?
    return {"n": len(m), "acuerdo": float((m.respalda == m.juez).mean()), "kappa": kappa(m.respalda, m.juez),
            "acuerdo_binario": float((binario(m.respalda) == binario(m.juez)).mean()),
            "kappa_binario": kappa(binario(m.respalda), binario(m.juez))}


def _rutas(corrida):
    base = AQUI.parents[1] / "procesado" / "rag"
    return (base / f"registro_{corrida}.jsonl", base / f"juicios_{corrida}.jsonl",
            AQUI / "revision" / f"citas_{corrida}.csv", base / f"clave_citas_{corrida}.csv")


def autoprueba():
    n = 0
    def check(cond, msg):
        nonlocal n
        assert cond, "FALLA: " + msg
        n += 1
    frs = [{"f": 3, "texto": "[F3] Caso X\n[párr. 224] La Corte ordena.\n[párr. 225] Otro."}]
    check(parrafo(frs, "F3:224") == "La Corte ordena." and parrafo(frs, "F9:1") == "", "texto del párrafo citado")
    registro = {"R1": {"pregunta": "¿P?", "respuesta_cruda_final": "Ordena algo [F3, párr. 224]. Sin cita.",
                       "fragmentos": frs}}
    juicios = [{"pregunta_id": "R1", "oraciones": [
        {"i": 1, "citas": [{"etiqueta": "F3:224", "valida": True, "respalda": "parcial"}]},
        {"i": 2, "citas": []}]}]
    p = pares(registro, juicios)
    check(len(p) == 1 and p.parrafo[0] == "La Corte ordena." and p.juez[0] == "parcial", "una fila por cita válida")
    df = pd.DataFrame({"pregunta_id": ["A"] * 5 + ["B"] * 2, "juez": "si"})
    check(len(muestra(df, 10)) == 5 and muestra(df, 10).groupby("pregunta_id").size().max() == 3, "a lo sumo 3 por pregunta")
    check(abs(kappa(["si", "no", "si", "no"], ["si", "no", "si", "no"]) - 1) < 1e-9, "kappa 1 si coinciden")
    check(abs(kappa(["si", "si", "no", "no"], ["si", "no", "si", "no"])) < 1e-9, "kappa 0 si el acuerdo es el del azar")
    hoja = pd.DataFrame({"id": [0, 1, 2], "respalda": ["Si", "no", ""]})
    r = comparar(hoja, pd.DataFrame({"id": [0, 1, 2], "juez": ["si", "parcial", "no"]}))
    check(r["n"] == 2 and r["acuerdo"] == 0.5 and r["acuerdo_binario"] == 0.5, "las filas vacías no cuentan")
    print(f"OK: {n} comprobaciones")


if __name__ == "__main__":
    if "--autoprueba" in sys.argv:
        autoprueba()
        sys.exit()
    accion, corrida = sys.argv[1], sys.argv[2]
    ruta_reg, ruta_jui, ruta_hoja, ruta_clave = _rutas(corrida)
    if accion == "generar":
        if ruta_hoja.exists():
            sys.exit(f"{ruta_hoja.name} ya existe y no se regenera (la muestra es fija)")
        registro = {json.loads(l)["pregunta_id"]: json.loads(l) for l in open(ruta_reg, encoding="utf-8") if l.strip()}
        juicios = [json.loads(l) for l in open(ruta_jui, encoding="utf-8") if l.strip()]
        m = muestra(pares(registro, juicios))
        ruta_hoja.parent.mkdir(exist_ok=True)
        m[["id", "pregunta", "oracion", "cita", "parrafo"]].assign(respalda="").to_csv(ruta_hoja, index=False, encoding="utf-8")
        m[["id", "pregunta_id", "cita", "juez"]].to_csv(ruta_clave, index=False, encoding="utf-8")
        print(f"{ruta_hoja}: {len(m)} citas de {m.pregunta_id.nunique()} preguntas")
    elif accion == "comparar":
        r = comparar(pd.read_csv(ruta_hoja, dtype={"respalda": str}, keep_default_na=False), pd.read_csv(ruta_clave))
        salida = AQUI.parents[1] / "procesado" / "rag" / f"validacion_juez_{corrida}.json"
        salida.write_text(json.dumps(r, indent=1), encoding="utf-8")
        print(json.dumps(r, indent=1), f"\n→ {salida}")
