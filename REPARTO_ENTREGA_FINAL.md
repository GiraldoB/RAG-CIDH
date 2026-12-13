# Entrega final: reparto entre dos y lo que te toca

Actualizado el 13-12-2026. Ahora somos dos: este documento reparte de nuevo el trabajo y trae lo que necesitas para
seguir sin preguntar.

## 0. Johan: lo único que falta es el artículo (entrega HOY, 13-12, a medianoche)

Todo lo demás está hecho y en `entrega-final`. Haz `git pull` y escribe el artículo con la sección 4.3 y estas cifras.

- **Plantilla:** la profesora no dio ninguna. Usa una de revista estándar a dos columnas (por ejemplo, la de IEEE en
  Word) y respeta el máximo de 10 hojas.
- **Datos:** se pueden enviar de cualquier manera. Byron sube a Drive el .zip de `procesado/` y `cuadernillos/` y te
  pasa el enlace para ponerlo en el artículo.

### Cifras del modelo final para el artículo

Partición de **prueba**: 80 preguntas redactadas por DeepSeek, corridas una sola vez, juez `gemma2:9b`, generador
`qwen2.5:14b`. Fuente: `procesado/rag/metricas_prueba_qwen.json` y `modelo_final.ipynb` §4–5.

| Métrica | Prueba (80) | Desarrollo (40) |
|---|---|---|
| Fidelidad (oraciones respaldadas) | 0,70 [0,64; 0,76] | 0,76 [0,69; 0,84] |
| Exactitud de citas (el párrafo citado respalda) | 0,51 [0,42; 0,59] | 0,52 [0,39; 0,66] |
| Citas inválidas en la respuesta final | 0 | 0 |
| Citas inválidas en el primer intento | 0 de 215 | 1 de 152 |
| Pertinencia: exhaustividad / precisión | 0,47 / 0,84 | 0,54 / 0,92 |
| Segundos por respuesta (RTX 4070, e5 en CPU) | 10 | 12 |

- **Por tipo (prueba, exactitud de citas):** lo más débil son las preguntas generales (0,31) y las de un caso
  concreto (0,35); doctrinales de C 0,51 y de B 0,58.
- **Abstención:** de las 13 preguntas sin respuesta en el corpus, 10 declinan o corrigen la premisa falsa y 3
  responden como si hubiera respuesta (R104, R108, R109). Esta cifra sale de leer las respuestas, no del juez.
- **El juez no es confiable para todo.** Frente a una revisión independiente de 40 citas: acuerdo binario 0,72
  (kappa 0,38), acuerdo exacto 0,45 (kappa 0,19). Es más duro que la revisión, así que la exactitud de citas
  probablemente está subestimada. Marca 0 atribuciones erróneas y 0 abstenciones: esas dos cifras suyas no se usan.
  Fuente: `procesado/rag/validacion_juez_desarrollo_qwen.json`.
- **Dilo así en el artículo:** la revisión de las 40 citas la hizo **Claude (otro LLM), no una persona**. Es una
  segunda opinión de otra familia de modelos; la validación humana del juez queda como trabajo futuro.
- **Juicios incompletos:** 23 de 360 oraciones sin juicio (cuentan como no respaldadas): la fidelidad es una cota
  inferior.
- **Compuerta de evidencia:** el coseno máximo no separa preguntas con y sin respuesta (0,83–0,90 frente a
  0,84–0,88), por eso está apagada.

**Evaluación humana de los temas (intrusión y nombres).** Fuente: `t3_intrusion.csv`, `t3_intrusion_por_tema.csv`
y `t3_nombres.csv` (en `procesado/clasificacion/resultados/`); el notebook `t3_temas.ipynb`, sección 7, las muestra.

| Prueba | Resultado |
|---|---|
| Intrusión, 2 integrantes | encuentran la intrusa en el 90 % de los ítems (Johan 20 de 20, Byron 16 de 20); kappa de Fleiss 0,75 |
| Nombres, abogado experto | media 1,20 de 2: 6 adecuados, 12 parciales, 2 no describen el tema (15 y 18) |
| Nombres, Johan | media 1,85 de 2; coincide con el abogado en 6 de 20 |

- **Quién calificó los nombres:** la hoja `nombres_abogado.csv` la llenó un abogado que trabaja con el sistema
  interamericano, en lugar de Byron. Es la opinión experta y la que más pesa. Dilo así en el artículo.
- **La hoja de intrusión de Byron** la hizo él; él mismo advierte que es la menos fiable.
- **DeepSeek** acertó 20 de 20 en la intrusión, pero la clave estaba en una carpeta que podía leer: **no la cites**.
- **Lectura:** para un lector, los temas son coherentes. Los nombres de DeepSeek orientan, pero el experto los ve casi
  siempre aproximados. El tema 18 («Citas de prueba y jurisprudencia») no es jurídico: va como limitación.

---

## 1. Qué pide la profesora

> Entrega final del proyecto, incluyendo la parte de aprendizaje no supervisado. Énfasis en el aprendizaje no
> supervisado y el modelo final (dónde se usó aprendizaje supervisado y dónde el no supervisado).
> - Entrega de datos y scripts generados para el proyecto.
> - Entrega de artículo en plantilla de revista, máximo 10 hojas.

**Fecha:** 13-12-2026 a medianoche (confirmada). No hay plantilla dada; los datos se pueden enviar de cualquier manera.

## 2. Dónde estamos

| Parte | Estado | Dónde |
|---|---|---|
| Entrega 1: recuperación (`buscar()`) | Hecha | `proyecto_corregido.ipynb`, cifras en `CAMBIOS.md` |
| Entrega 2: Tarea 1 (artículos violados) y Tarea 2 (sección del fragmento) | Hechas | `t1_articulos.ipynb`, `t2_secciones.ipynb`, `articulo/Articulo_entrega2.docx` |
| Tarea 3: temas no supervisados | **Hecha**, falta la evaluación humana | `temas/`, `t3_temas.ipynb` |
| Explorar casos por tema sin escribir consulta | Hecho (`listar_temas()`, `casos_por_tema()`) | `temas/explorar.py` |
| RAG completo: buscador fuera del notebook, generación con citas, filtros por sección y tema, página web, evaluación | **Hecho** (13-dic), evaluado en prueba; el juez se comparó con una revisión de Claude (no humana) | `sistema/`, `modelo_final.ipynb` |
| Datos y scripts: `DATOS.md`, README al día, orden de ejecución | **Hecho** por Byron (13-dic): revísalo | `DATOS.md`, `README.md`, `datos_inventario.csv` |
| Artículo de 10 hojas en la plantilla | **Falta** | Lo haces tú, con las cifras del RAG que te pasa Byron (sección 4.3) |

### Resultados de la Tarea 3, en una mirada

- **Datos:** 36.813 fragmentos de Hechos y Fondo, de 401 casos.
- **Comparación:** 4 familias de métodos y 15 configuraciones, cada una con 3 semillas: LDA, NMF, K-means sobre e5 y
  UMAP + HDBSCAN (la receta de BERTopic).
- **Elegido: NMF con 20 temas.** Es el mejor en las tres métricas internas a la vez: coherencia NPMI 0,291, diversidad
  0,96 y estabilidad entre semillas (ARI) 0,776.
- **Resultado negativo para el artículo:** UMAP + HDBSCAN deja sin tema entre el 37,5 % y el 41,9 % de los fragmentos,
  y muchos de sus temas son un solo caso. Los embeddings e5 agrupan fragmentos del mismo caso antes que del mismo
  problema jurídico.
- **Validación con los Cuadernillos de la Corte:** el tema 2 reproduce «Desaparición forzada» con F1 0,89, cuando el
  azar da 0,34 (prueba de permutación, p = 0,001). Los 5 Cuadernillos superan al azar, y 13 de los 15 artículos
  violados también; los artículos 8 y 25, que están en casi todos los casos, no.
- **Filtro por tema en el buscador:** si el modelo adivina el tema, la búsqueda empeora un poco. Si el usuario lo elige
  bien, el nDCG@10 del conjunto C pasa de 0,12 a 0,22. **Decisión:** el tema es un filtro que elige el usuario, nunca
  automático.
- **Nombres de los temas:** los propuso un LLM (DeepSeek) y los revisó Claude. Están en `temas/nombres_temas.csv`. Un abogado experto
  los calificó: 6 de 20 adecuados, 12 parciales y 2 que no describen el tema (sección 0).

Todas esas cifras salen de tablas guardadas en `procesado/clasificacion/resultados/t3_*.csv`. El notebook
`t3_temas.ipynb` las muestra con su lectura, incluida la sección 6, «Revisión crítica», con las limitaciones.

## 3. El nuevo reparto

| Byron | Tú |
|---|---|
| RAG completo: buscador fuera del notebook con filtros por tema y artículo, generación con citas (Ollama, en local con GPU), evaluación y juez | Evaluación humana de los temas (20 min) |
| `modelo_final.ipynb`: demostración y evaluación del sistema | `DATOS.md`, README al día y orden de ejecución |
| Le pasa al artículo las cifras y figuras del RAG el viernes 11 | **El artículo**: estructura, recorte de E1 y E2, sección de temas y arquitectura; integra el RAG cuando llegue |
| Evaluación humana de los temas (20 min) | Revisión humana de una muestra de respuestas del RAG (unos 30 min, cuando Byron te pase la hoja) |

**Por qué así:** el RAG necesita los 2,6 GB de datos, la GPU y los modelos de Ollama, que ya están en el equipo de Byron.
El artículo y los datos se pueden hacer desde cualquier computador, con el repositorio y las tablas.

## 4. Tu parte, paso a paso

### 4.0 Preparar el entorno (20 min)

1. Trae la rama: `git fetch` y `git checkout entrega-final`. Byron la tiene que subir primero.
2. Pide a Byron la carpeta `procesado/` por Drive. Son unos 2,6 GB con `casos/`, `corpus/` y `cuadernillos/`; para el
   artículo basta con `procesado/clasificacion/resultados/` y `procesado/figuras/`.
3. Python 3.11 e instala: `pip install -r requirements.txt`.
4. Define la carpeta del proyecto (PowerShell): `$env:CORTEIDH_BASE = "C:\ruta\al\proyecto"`.
5. Comprueba que todo corre:
   ```
   python temas/pruebas_temas.py          # debe terminar en «OK: 42 comprobaciones»
   python clasificacion/pruebas_comun.py
   python pruebas_notebook.py proyecto_corregido.ipynb
   ```
6. Lee `CLAUDE.md`, la guía del repositorio: mapa de archivos, convenciones y tropiezos conocidos. Si usas Claude Code,
   lo lee solo.

### 4.1 Evaluación humana de los temas (20 min, hoy)

**Hecha el 13-12.** Las cifras están en la sección 0.

Las instrucciones están en `temas/revision/instrucciones_humanas.md`. En resumen:

1. Copia `temas/revision/intrusion_hoja.csv` como `intrusion_TUSINICIALES.csv`. En cada fila hay 6 palabras: 5 de un
   tema y 1 intrusa. Escribe la intrusa en la columna `intrusa`.
2. Copia `temas/revision/nombres_hoja.csv` como `nombres_TUSINICIALES.csv` y califica cada nombre: 2 adecuado, 1
   parcial, 0 no lo describe.
3. **Hazlo solo, sin hablar con Byron, sin mirar `temas/nombres_temas.csv` ni `procesado/temas/`.** Si no, el acuerdo
   entre los dos no mide nada.
4. Haz commit de tus dos hojas. Cuando estén las de los dos, se corre `python temas/revision_humana.py puntuar`.

### 4.2 Datos y scripts (medio día)

**`DATOS.md` nuevo**, en la raíz:
- qué genera cada script, en qué carpeta, su tamaño y su suma SHA-256;
- dónde descargar los datos (el medio que pida la profesora).

Para sacar tamaños y sumas:
```
python -c "import hashlib,pathlib; [print(p, p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(pathlib.Path('procesado').rglob('*')) if p.is_file()]"
```

**`README.md` al día:**
- La Tarea 2 tiene **7 secciones**, no 6 (se agregó «Otra»).
- Agregar la Tarea 3 (temas) y el modelo final (RAG), con sus notebooks.
- Orden de ejecución de punta a punta:
  1. `proyecto_corregido.ipynb` (Entrega 1);
  2. `clasificacion/construir_conjuntos.py`;
  3. `t1_articulos.ipynb` y `t2_secciones.ipynb`;
  4. `temas/comparar_temas.py`, `temas/ajustar_final.py`, `temas/evaluar_filtro.py`, `temas/validar_robustez.py` y
     `t3_temas.ipynb`;
  5. `modelo_final.ipynb`.
- Integrantes: quitar a quien ya no está, si así lo acuerdan.

**Hecho cuando:** otra persona, con el README y `DATOS.md`, sabe qué correr y en qué orden.

### 4.3 El artículo (lo más grande: miércoles a sábado)

**Punto de partida:**
- `articulo/Articulo_entrega2.docx`: 12.450 palabras, 19 figuras y 9 tablas. Hay que recortar más de la mitad.
- **Plantilla:** la de la profesora. Si llega, ponla en `articulo/`.

**Presupuesto por sección** (máximo 10 hojas, 6 figuras y 5 tablas):

| Sección | Contenido | Hojas | De dónde sale |
|---|---|---|---|
| Resumen e introducción | Problema, objetivo, aportes | 0,75 | — |
| Trabajos relacionados | RAG jurídico, modelos de temas, predicción de decisiones | 0,5 | Referencias de los artículos anteriores |
| Corpus y preprocesamiento | 596 sentencias, 437 casos, fragmentos | 1 | `CAMBIOS.md`, README |
| Arquitectura del modelo final | Diagrama y **tabla supervisado / no supervisado** | 0,75 | Abajo |
| **Aprendizaje no supervisado: temas** | Métodos, evaluación interna, externa y humana, filtro | 2,25 | `t3_temas.ipynb`, `t3_*.csv`, figuras `t3_*.png` |
| Componentes supervisados | Tarea 1 (F1 macro 0,62) y Tarea 2, solo lo esencial | 1,25 | `Articulo_entrega2.docx` |
| Recuperación y generación | nDCG de la Entrega 1, evaluación del RAG | 1,75 | `CAMBIOS.md` y las cifras de Byron (viernes) |
| Discusión, limitaciones y ética | Alegatos frente a pronunciamientos, juez LLM, conjunto C | 0,5 | `t3_temas.ipynb` §6, `CLAUDE.md` (tropiezos) |
| Conclusiones | | 0,25 | |
| Referencias | | 0,75 | |

**La tabla central**, que responde lo que pide la profesora:

| Componente | Tipo de aprendizaje | Etiquetas |
|---|---|---|
| TF-IDF y BM25 | No supervisado | Ninguna |
| Embeddings e5-base | Preentrenado, sin ajuste | Ninguna nuestra |
| Fusión RRF | Sin entrenamiento | Ninguna |
| **Temas (NMF, 20 temas)** | **No supervisado** | Ninguna; se validan después con artículos y Cuadernillos |
| Tarea 1: artículos violados | Supervisado | Puntos resolutivos |
| Tarea 2: sección del fragmento | Supervisado | Secciones detectadas en el PDF |
| Generador (LLM local) | Preentrenado | Ninguna; el *prompt* se ajusta solo con desarrollo |
| Juez de la evaluación (otro LLM) | Preentrenado | Validado con la muestra humana |

**Figuras de temas ya listas**, en `procesado/figuras/`:
- `t3_comparacion.png`: coherencia frente a estabilidad, y acuerdo con la Corte;
- `t3_cuadernillos_temas.png`: casos de cada Cuadernillo por tema;
- `t3_filtro.png`: efecto del filtro por tema.

Elige 2 para el artículo; la tercera puede ir como tabla.

**Hecho cuando:** cabe en 10 hojas de la plantilla, cada cifra tiene su fuente y Byron leyó tus secciones y tú las suyas.

### 4.4 Revisión de respuestas del RAG (unos 30 min)

**Hecha el 13-12 por Claude, a pedido del equipo** (no es una revisión humana; ver la sección 0). Lo de abajo queda
como instrucción por si alguien la repite a mano.

La hoja es `sistema/evaluacion/revision/citas_desarrollo_qwen.csv`: 40 citas reales del sistema. En cada fila lee la
`oracion` y el `parrafo` citado y escribe en `respalda`:
- `si`: el párrafo dice lo que afirma la oración;
- `parcial`: dice una parte, o lo dice con matices que la oración pierde;
- `no`: no lo dice, o lo dijo una de las partes (Estado, Comisión, representantes) y la oración se lo atribuye a la Corte.

No mires `procesado/rag/clave_citas_*.csv` (lo que dijo el juez) antes de terminar. Después:
`python sistema/evaluacion/hoja_humana.py comparar desarrollo_qwen` da el acuerdo y el kappa con el juez. Sirve para
validar al juez LLM: un juicio de LLM que no se compara con personas no vale en el artículo.

## 5. Calendario

| Día | Tú | Byron |
|---|---|---|
| mié 9 | Entorno; evaluación humana de temas; pedir fecha, plantilla y forma de entregar datos | Entorno del RAG; buscador fuera del notebook con filtro por tema |
| jue 10 | `DATOS.md` y README; esqueleto del artículo en la plantilla; recortar E1 y E2 | Generador con citas; preguntas de evaluación |
| vie 11 | Sección de temas, arquitectura y tabla supervisado / no supervisado | Evaluación del RAG; **te pasa cifras y figuras**; hoja para la revisión humana |
| sáb 12 | Revisión humana de respuestas; integrar el RAG; artículo completo | Lee tus secciones; `modelo_final.ipynb` ejecutado |
| dom 13 | **Congelar:** releer, revisar cifras contra las tablas, PDF final | Notebooks ejecutados de nuevo, pruebas, datos empaquetados |
| lun 14 | Entrega | Entrega |

Si la fecha resulta ser otra, se mueve todo igual.

## 6. Reglas que no se rompen

- **Todo en español:** código, nombres, comentarios, documentos y commits. **Coma decimal** en los documentos (0,62); en el
  código y los CSV, punto.
- **Ninguna cifra de memoria:** toda cifra del artículo sale de una tabla guardada o de `CAMBIOS.md`.
- **Sin fugas:** nada se ajusta con los datos de prueba, y el LLM que juzga no es el que genera.
- **Juicios de LLM:** se dicen como tales y se validan contra una muestra humana. Los nombres de los temas son de
  DeepSeek, revisados.
- **«Sentencia» no es «caso»:** hay 596 sentencias y 437 casos. Un fragmento es un trozo de hasta 250 palabras.
- **Git:**
  - commits pequeños en español;
  - trabaja en una rama tuya que salga de `entrega-final` (por ejemplo `articulo-final`) y la unen al final;
  - nunca subas `casos/`, `corpus/`, `procesado/`, `cuadernillos/`, claves ni `.env`.

## 7. Pendientes abiertos

1. **Profesora:** fecha exacta, plantilla del artículo y cómo quiere los datos. Pregúntale hoy.
2. **Buscador temático de la SCJN** (`https://corteidh.scjn.gob.mx/buscador/busqueda`): organiza la jurisprudencia de
   la Corte por tema y subtema. Serviría como tercera validación de los temas, pero bloquea el acceso automático. Queda
   pendiente: si puedes abrirlo en tu navegador, mira si lista casos por tema y si se puede exportar.
3. **Prueba de intrusión de DeepSeek:** acertó 20 de 20, pero la clave estaba en una carpeta que podía leer. Se repite en
   una carpeta aislada antes de citarla.
4. **Conjunto C:** 5 subtemas mal extraídos (C019, C020, C021, C033 y C034) quedan fuera de las evaluaciones nuevas.
   Va como limitación.
