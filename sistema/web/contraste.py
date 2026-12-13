"""Contraste WCAG 2.1 de los pares de color de la interfaz.

Lee los tokens hexadecimales de :root en estilos.css y comprueba cada par que la página usa como texto sobre fondo
(4,5:1) o como borde de control (3:1). Uso: python sistema/web/contraste.py [--autoprueba]
"""
import re
import sys
from pathlib import Path

ESTILOS = Path(__file__).parent / "estilos.css"

TEXTO = [("tinta", "papel"), ("tinta", "papel-claro"), ("tenue", "papel"), ("tenue", "papel-claro"),
         ("petroleo", "papel"), ("petroleo", "papel-claro"), ("vino", "papel"), ("vino", "papel-claro"),
         ("vino", "vino-claro"), ("petroleo", "petroleo-claro"), ("ambar-tinta", "ambar"),
         ("#FFFFFF", "vino"), ("#FFFFFF", "vino-oscuro"), ("papel", "tinta"),
         ("#6B7480", "papel-claro")]   # texto de ejemplo del buscador (::placeholder): justo 4,50
BORDES = [("borde-fuerte", "papel"), ("borde-fuerte", "papel-claro")]

n = 0


def check(cond, msg):
    global n
    if not cond:
        raise SystemExit("FALLA: " + msg)
    n += 1


def tokens(css):
    """Los colores #RRGGBB declarados en el primer bloque :root."""
    raiz = re.search(r":root\s*\{(.*?)\}", css, re.S).group(1)
    return {k: v for k, v in re.findall(r"--([\w-]+):\s*(#[0-9A-Fa-f]{6})\b", raiz)}


def luminancia(hexa):
    canales = [int(hexa[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    r, g, b = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in canales]
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contraste(a, b):
    la, lb = sorted((luminancia(a), luminancia(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def autoprueba():
    check(round(contraste("#000000", "#FFFFFF"), 2) == 21.0, "negro sobre blanco es 21:1")
    check(abs(contraste("#777777", "#FFFFFF") - 4.48) < 0.01, "#777 sobre blanco es 4,48:1")
    check(contraste("#123456", "#ABCDEF") == contraste("#ABCDEF", "#123456"), "el contraste no depende del orden")
    check(tokens(":root { --a: #112233; --b: 1px; }\n.x { --c: #445566; }") == {"a": "#112233"}, "solo los colores de :root")


def main():
    if "--autoprueba" in sys.argv:
        autoprueba()
    else:
        t = tokens(ESTILOS.read_text(encoding="utf-8"))
        color = lambda x: x if x.startswith("#") else t[x]
        for minimo, pares in ((4.5, TEXTO), (3.0, BORDES)):
            for a, b in pares:
                c = contraste(color(a), color(b))
                print(f"{a:>14} sobre {b:<14} {c:5.2f}:1".replace(".", ","))
                check(c >= minimo, f"{a} sobre {b}: {c:.2f} < {minimo}")
    print(f"OK: {n} comprobaciones")


if __name__ == "__main__":
    main()
