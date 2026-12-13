"""Partición fija de las preguntas del RAG en desarrollo (40) y prueba (80), estratificada por tipo.

Uso:  python sistema/evaluacion/preparar_preguntas.py              # escribe particion_preguntas.csv una sola vez
      python sistema/evaluacion/preparar_preguntas.py --autoprueba

preguntas.csv: 120 preguntas redactadas por DeepSeek a partir de los Cuadernillos (doctrinal_c), del conjunto B
(doctrinal_b) y de casos concretos, más 20 sin respuesta en el corpus. No tienen revisión humana completa: se dice
así en el artículo. Como DeepSeek redactó las preguntas, DeepSeek no puede ser el juez.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
PREGUNTAS, PARTICION = AQUI / "preguntas.csv", AQUI / "particion_preguntas.csv"
N_DESARROLLO, SEMILLA = 40, 42


def particionar(df, n_desarrollo=N_DESARROLLO, semilla=SEMILLA):
    """Cada tipo aporta a desarrollo su parte proporcional (resto mayor; empates por nombre del tipo); dentro del tipo,
    permutación con semilla 42 sobre los ids ordenados. Solo depende de pregunta_id y tipo."""
    cuenta = df.tipo.value_counts().sort_index()
    exacto = cuenta * n_desarrollo / len(df)
    cupo = exacto.astype(int)
    for t in sorted(cuenta.index, key=lambda t: (-(exacto[t] - cupo[t]), t))[:n_desarrollo - int(cupo.sum())]:
        cupo[t] += 1
    rng = np.random.default_rng(semilla)
    filas = []
    for tipo in cuenta.index:
        ids = sorted(df.pregunta_id[df.tipo == tipo])
        filas += [(ids[p], "desarrollo" if j < cupo[tipo] else "prueba") for j, p in enumerate(rng.permutation(len(ids)))]
    return pd.DataFrame(sorted(filas), columns=["pregunta_id", "particion"])


def autoprueba():
    n = 0
    def check(cond, msg):
        nonlocal n
        assert cond, "FALLA: " + msg
        n += 1
    df = pd.DataFrame({"pregunta_id": [f"R{i:03d}" for i in range(120)],
                       "tipo": ["a"] * 45 + ["b"] * 20 + ["c"] * 15 + ["d"] * 20 + ["e"] * 10 + ["f"] * 10})
    p = particionar(df)
    check(p.particion.value_counts().to_dict() == {"prueba": 80, "desarrollo": 40}, "40 de desarrollo y 80 de prueba")
    dev = df.merge(p).query("particion == 'desarrollo'").tipo.value_counts()
    check(dev["a"] == 15 and dev["b"] == 7 and dev["e"] >= 3, "cada tipo aporta su parte proporcional")
    check(p.equals(particionar(df.sample(frac=1, random_state=1))), "no depende del orden de las filas")
    print(f"OK: {n} comprobaciones")


if __name__ == "__main__":
    if "--autoprueba" in sys.argv:
        autoprueba()
    elif PARTICION.exists():
        sys.exit(f"{PARTICION.name} ya existe y no se regenera")
    else:
        df = pd.read_csv(PREGUNTAS, dtype=str, keep_default_na=False)
        p = particionar(df)
        p.to_csv(PARTICION, index=False)
        print(p.particion.value_counts().to_dict(), df.merge(p).query("particion == 'desarrollo'").tipo.value_counts().to_dict())
