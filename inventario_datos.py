"""Inventario de los datos que no van en git: ruta, tamaño y SHA-256 de cada archivo, para comprobar que la copia
de Drive es la misma con la que se obtuvieron las cifras.

Uso:  python inventario_datos.py              # escribe datos_inventario.csv (este sí va en git)
      python inventario_datos.py --comprobar  # compara la copia local con datos_inventario.csv
"""
import csv
import hashlib
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
CARPETAS = ["procesado", "cuadernillos"]           # casos/ y corpus/ se regeneran con la descarga del notebook
FUERA = ["procesado/rag/embeddings_e5_large"]      # experimento descartado (e5-large no mejoró): no se entrega
SALIDA = RAIZ / "datos_inventario.csv"


def sha256(ruta):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def archivos():
    for c in CARPETAS:
        for p in sorted((RAIZ / c).rglob("*")):
            rel = p.relative_to(RAIZ).as_posix()
            if p.is_file() and not any(rel.startswith(f) for f in FUERA):
                yield rel, p


if __name__ == "__main__":
    if "--comprobar" in sys.argv:
        esperado = {f["ruta"]: f for f in csv.DictReader(open(SALIDA, encoding="utf-8"))}
        malos = [r for r, f in esperado.items()
                 if not (RAIZ / r).exists() or str((RAIZ / r).stat().st_size) != f["bytes"] or sha256(RAIZ / r) != f["sha256"]]
        print(f"{len(esperado) - len(malos)} de {len(esperado)} archivos iguales" + (f"; distintos o faltantes: {malos[:10]}" if malos else ""))
        sys.exit(1 if malos else 0)
    with open(SALIDA, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ruta", "bytes", "sha256"])
        n = total = 0
        for rel, p in archivos():
            w.writerow([rel, p.stat().st_size, sha256(p)])
            n, total = n + 1, total + p.stat().st_size
    print(f"{SALIDA.name}: {n} archivos, {total / 1e9:.2f} GB")
