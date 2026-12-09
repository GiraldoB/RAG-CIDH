# Instrucciones para DeepSeek: prueba de intrusión de palabras

Eres un evaluador más en una prueba de intrusión de palabras sobre temas de sentencias de la Corte Interamericana de
Derechos Humanos. Tu resultado se informa aparte del de los evaluadores humanos y se compara con ellos.

## Qué leer

Lee **solo** `temas/revision/intrusion_hoja.csv`. No abras ningún otro archivo del proyecto: en particular, no abras
`procesado/temas/` ni `temas/nombres_temas.csv`, porque contienen la respuesta.

## Qué hacer

Cada fila tiene 6 palabras (lemas en español). Cinco son las palabras más fuertes de un tema y una es intrusa: viene de
otro tema. Para cada fila, elige la palabra que menos encaja con las otras cinco.

- Elige exactamente una palabra, escrita igual que en la lista.
- Si dudas, elige igual la más probable. No dejes filas vacías.
- No expliques nada en el archivo.

## Qué escribir

Crea `temas/revision/intrusion_deepseek.csv`, con las mismas columnas que la hoja (`item,palabras,intrusa`), las mismas
20 filas en el mismo orden y la columna `intrusa` llena. Usa UTF-8.

Al terminar, responde solo: «20 ítems respondidos».
