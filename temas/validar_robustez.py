"""Revisión crítica del modelo de temas elegido (NMF con 20 temas). Responde a tres objeciones:

1. El F1 de alineación toma el mejor de 20 temas: aunque no hubiera relación, saldría alto. Prueba de permutación
   (1.000 barajadas, semilla 42) contra los Cuadernillos y los artículos violados -> t3_alineacion_nula.csv.
2. Los umbrales de pertenencia (3 fragmentos y el 10 % del caso) se fijaron a mano. Se recalculan las cifras con otros
   umbrales y contando solo los fragmentos con tema claro (peso >= 0,3) -> t3_sensibilidad_pertenencia.csv.
   Es una prueba de robustez: no se usa para cambiar los umbrales, que se elegirían con las etiquetas de validación.
3. (En el notebook) La elección del modelo usó también métricas externas; se comprueba que solo con las internas
   (coherencia, diversidad, estabilidad) se elige el mismo.

Uso: python temas/validar_robustez.py > procesado/temas/validar_robustez.log 2>&1      (CPU, un par de minutos)
"""
import sys

import numpy as np
import pandas as pd

from temas import (DIR_TEMAS, alineacion, alineacion_nula, etiquetas_articulos, etiquetas_cuadernillos,
                   temas_por_caso)

sys.path.insert(0, "clasificacion")
from comun import guardar_tabla  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
TEMA_AMPLIO = 11          # «Uso de la fuerza policial»: el tema con más casos y menor coherencia

f = pd.read_parquet(DIR_TEMAS / "fragmentos_temas.parquet")
etq, casos = f["tema"].to_numpy(), f["caso_id"].to_numpy()
Y_art, Y_cuad = etiquetas_articulos(), etiquetas_cuadernillos()

# 1. Permutación, con la pertenencia del modelo final
memb = temas_por_caso(etq, casos)
nula = pd.concat([alineacion_nula(memb, Y_cuad).assign(fuente="cuadernillos"),
                  alineacion_nula(memb, Y_art).assign(fuente="articulos")])
guardar_tabla(nula.round(4).set_index(["fuente", "etiqueta"]), "t3_alineacion_nula")
print(nula.round(3).to_string(), "\n")

# 2. Sensibilidad a los umbrales de pertenencia
filas = []
for min_peso in (0.0, 0.3):
    e = np.where(f["peso"].to_numpy() >= min_peso, etq, -1)
    for min_n in (1, 3, 5):
        for min_frac in (0.05, 0.1, 0.2):
            m = temas_por_caso(e, casos, min_frac=min_frac, min_n=min_n)
            ac, aa = alineacion(m, Y_cuad), alineacion(m, Y_art)
            filas.append({"min_peso": min_peso, "min_n": min_n, "min_frac": min_frac,
                          "casos_con_tema": m.caso_id.nunique(),
                          "temas_por_caso": m.groupby("caso_id").size().mean(),
                          "casos_tema_amplio": int((m.tema == TEMA_AMPLIO).sum()),
                          "casos_por_tema_mediana": m.groupby("tema").size().median(),
                          "f1_cuadernillos": ac.f1.mean(), "f1_cuadernillos_base": ac.f1_base.mean(),
                          "f1_articulos": aa.f1.mean(), "f1_articulos_base": aa.f1_base.mean(),
                          "actual": min_peso == 0 and min_n == 3 and min_frac == 0.1})
tabla = guardar_tabla(pd.DataFrame(filas).round(4), "t3_sensibilidad_pertenencia")
print(tabla.to_string())
