# Evaluación humana de los temas (los 3 integrantes, unos 20 minutos cada uno)

Haga la parte 1 **antes** de la 2 y sin mirar `temas/nombres_temas.csv`, las fichas de `procesado/temas/fichas/` ni la clave
`procesado/temas/intrusion_clave.csv`. Cada uno trabaja solo, sin comentar las respuestas.

## 1. Intrusión de palabras (unos 10 minutos)

1. Copie `temas/revision/intrusion_hoja.csv` como `temas/revision/intrusion_XXX.csv`, con sus iniciales en lugar de XXX.
2. Ábralo en Excel o en un editor. Cada fila tiene 6 palabras: 5 son de un mismo tema jurídico y 1 es intrusa.
3. En la columna `intrusa`, escriba la palabra que no encaja, igual que en la lista. Una por fila, sin dejar vacías.
4. Guarde como CSV UTF-8.

## 2. Nombres de los temas (unos 10 minutos)

1. Copie `temas/revision/nombres_hoja.csv` como `temas/revision/nombres_XXX.csv`.
2. Para cada tema, lea las palabras clave y califique si el nombre lo describe: **2** adecuado, **1** parcial,
   **0** no lo describe.
3. Si quiere, abra la ficha del tema (`procesado/temas/fichas/tema_0XX.md`) para ver fragmentos de ejemplo.

## 3. Avisar

Cuando estén las 3 hojas de intrusión y las 3 de nombres, corra:

```
python temas/revision_humana.py puntuar
```

Eso escribe `t3_intrusion.csv` (precisión del modelo y kappa de Fleiss entre ustedes) y `t3_nombres.csv`.
