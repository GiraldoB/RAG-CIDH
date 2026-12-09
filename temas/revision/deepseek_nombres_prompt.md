# Instrucciones para DeepSeek (opencode): poner nombre a los temas de las sentencias de la Corte IDH

Copia todo este archivo como mensaje a opencode, abierto en la carpeta del proyecto.

---

Eres un abogado que conoce la jurisprudencia de la Corte Interamericana de Derechos Humanos.

Un modelo no supervisado agrupó los fragmentos de las secciones Hechos y Fondo de las sentencias en temas. En la carpeta
`procesado/temas/fichas/` hay un archivo `.md` por tema. Cada ficha trae:

- las **palabras clave** del tema (lemas, en orden de importancia);
- los **casos** con más fragmentos en el tema y cuántos fragmentos aporta cada uno;
- **fragmentos representativos**, los más cercanos al centro del tema.

**Tarea:** lee cada ficha entera y ponle al tema un nombre y una descripción.

1. **Nombre:** de 2 a 6 palabras, en el lenguaje de la Corte. Ejemplos de estilo: «Desaparición forzada de personas»,
   «Propiedad comunal indígena», «Garantías judiciales en la jurisdicción militar». Sin nombres de casos ni de países,
   salvo que el tema sea de verdad un solo país o un solo caso.
2. **Descripción:** una oración de máximo 30 palabras que diga qué tienen en común los fragmentos.
3. **Tipo**, una de estas etiquetas:
   - `sustantivo`: un derecho, un tipo de violación o un grupo de víctimas (lo esperado);
   - `procesal`: trámite, prueba, plazos, competencia o fórmulas que se repiten en muchas sentencias;
   - `caso`: casi todo viene de un solo caso o de casos del mismo hecho (por ejemplo, una misma masacre);
   - `mixto`: los fragmentos no tienen un tema común claro.
4. **Confianza:** `alta`, `media` o `baja`.

**Criterios:**

1. Decide por los **fragmentos**, no solo por las palabras clave: las palabras clave son lemas y pueden engañar.
2. Si dos fichas parecen el mismo tema, dilo en `parecido_a` con el número de la otra ficha.
3. No inventes: si la ficha no alcanza para decidir, usa `mixto` y confianza `baja`.

**Salida:** por cada ficha agrega **una línea** al final de `procesado/temas/nombres_deepseek.jsonl`, en JSON válido y
sin texto adicional:

```json
{"tema": 7, "nombre": "Desaparición forzada de personas", "descripcion": "Detención seguida de la negativa a informar el paradero de la víctima y búsqueda de sus restos.", "tipo": "sustantivo", "confianza": "alta", "parecido_a": null}
```

Cuando termines, escribe solo cuántas fichas procesaste y cuántas quedaron como `caso` o `mixto`.
