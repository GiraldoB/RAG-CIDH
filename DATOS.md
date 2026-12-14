# Datos del proyecto

Los datos no van en git: pesan cerca de 2 GB y casi todos se regeneran con los scripts. Se entregan aparte (carpeta
compartida del proyecto) y se colocan en la raíz del repositorio, junto a este archivo.

## Cómo comprobar que la copia es la buena

`datos_inventario.csv` (sí está en git) tiene la ruta, el tamaño y la suma SHA-256 de cada archivo de `procesado/` y
`cuadernillos/` con el que se obtuvieron las cifras del artículo.

```
python inventario_datos.py --comprobar     # «N de N archivos iguales» si la copia coincide
```

Si se vuelve a ejecutar algo y cambian los datos, se regenera con `python inventario_datos.py` y se hace commit del CSV.

## Qué hay y qué lo genera

Orden de ejecución de punta a punta. Cada paso lee lo que dejó el anterior.

| Paso | Script o notebook | Escribe | Tiempo |
|---|---|---|---|
| 1 | `proyecto_corregido.ipynb` con `DESCARGAR = True` | `casos/` (PDF de sentencias y resúmenes), `corpus/` | ~80 min |
| 2 | `proyecto_corregido.ipynb` (Entrega 1) | `procesado/corpus_limpio.parquet`, `parrafos.parquet`, `config_preprocesamiento.json`, tablas `tabla_*.csv`; `procesado/caracteristicas/` (`chunks.parquet`, `embeddings.npy`, `indice.faiss`, `tfidf_vectorizer.joblib`); `procesado/evaluacion/`; figuras `fig*.png` | ~100 min con GPU (52 de ablaciones; `EJECUTAR_ABLACIONES = False` las salta) |
| 3 | `python evaluacion/extraer_cuadernillos.py cuadernillos procesado/corpus_limpio.parquet` | `evaluacion/consultas_cuadernillos.csv`, `qrels_cuadernillos.csv` (conjunto C; ya están en git) | segundos |
| 4 | `python clasificacion/construir_conjuntos.py` | `procesado/clasificacion/articulos.parquet`, `secciones.parquet`, `secciones_sin_etiqueta.parquet` | ~2 min |
| 5 | `t1_articulos.ipynb`, `t2_secciones.ipynb` (Entrega 2, supervisado) | `procesado/clasificacion/resultados/`, embeddings de la Tarea 2, figuras `c0*.png`, `c2*.png` | con GPU |
| 6 | `python temas/comparar_temas.py` | `procesado/temas/fragmentos.parquet`, `etiquetas_*.npy`, tabla `t3_comparacion.csv` | con GPU |
| 7 | `python temas/ajustar_final.py` | `procesado/temas/modelo_nmf.joblib`, `fragmentos_temas.parquet`, `casos_temas.parquet`, `fichas/` | <1 min |
| 8 | `python temas/evaluar_filtro.py`, `python temas/validar_robustez.py`, `t3_temas.ipynb` (Tarea 3, no supervisado) | tablas `t3_*.csv`, figuras `t3_*.png` | unos minutos (CPU) |
| 9 | `python -m sistema.secciones` | `procesado/rag/secciones_chunks.parquet` (sección de cada fragmento para el filtro del RAG) | — |
| 10 | `ejecutar_evaluacion.py --particion desarrollo --corrida desarrollo_qwen`; al final, una vez, `--particion prueba --corrida prueba_qwen --confirmar-prueba`; después `hoja_humana.py generar\|comparar desarrollo_qwen` (todos en `sistema/evaluacion/`, con `RAG_JUEZ_MODELO=gemma2:9b`) | `procesado/rag/registro_<corrida>.jsonl`, `juicios_<corrida>.jsonl`, `metricas_<corrida>.json`, `validacion_juez_desarrollo_qwen.json` | 10–12 s por respuesta con `qwen2.5:14b` en una RTX 4070, más el juez |
| 11 | `modelo_final.ipynb` (modelo final) | figuras `mf_*.png`; lee todo lo anterior | — |

Para el paso 9 hacen falta las respuestas ya guardadas de DeepSeek en `procesado/rag/secciones_otras/`: vienen en la
copia de los datos y no se regeneran sin una clave de API.

## Archivos principales

| Archivo | Filas | Qué es |
|---|---|---|
| `procesado/corpus_limpio.parquet` | 886 documentos (596 sentencias y 290 resúmenes) | texto limpio, título, Estado, fecha, año, tipo de sentencia, `caso_id` |
| `procesado/parrafos.parquet` | 146.627 | párrafos con `doc_id`, `parte` (cuerpo o resolutivos), número y sección |
| `procesado/caracteristicas/chunks.parquet` | 79.799 | fragmentos de hasta 250 palabras con metadatos y texto normalizado |
| `procesado/caracteristicas/embeddings.npy`, `indice.faiss` | 79.799 | e5-base, 768 dimensiones, mismo orden que `chunks.parquet` |
| `procesado/manifiesto.json` | — | tamaño y SHA-256 de los tres anteriores, con el número de filas |
| `procesado/temas/casos_temas.parquet` | — | temas de cada caso (un caso puede tener varios): lo usa el filtro por tema del RAG |
| `procesado/temas/modelo_nmf.joblib` | — | vocabulario, TF-IDF y NMF de 20 temas |
| `procesado/rag/secciones_chunks.parquet` | 79.799 | sección (7 clases) de cada fragmento, para el filtro del RAG |
| `procesado/rag/registro_*.jsonl` | una por pregunta | cada respuesta del RAG con sus fragmentos, citas y tiempos |

## Lo que no se entrega

- `casos/` y `corpus/`: se regeneran con el paso 1 desde el sitio de la Corte IDH.
- `procesado/rag/embeddings_e5_large/`: experimento con un modelo de embeddings más grande que no mejoró la
  recuperación y se descartó.

## Reproducibilidad

- **NMF con 20 temas se reproduce exactamente entre equipos.** Se repitió la Tarea 3 en un segundo equipo, con los
  embeddings de la Tarea 2 recalculados: el modelo elegido dio las mismas palabras clave, coherencia, estabilidad,
  temas por caso y validación externa, y el filtro por tema solo cambió en el cuarto decimal.
- **Las alternativas no son deterministas entre equipos.** LDA, K-means y UMAP + HDBSCAN dependen del cálculo en
  paralelo y de pequeñas diferencias numéricas en los embeddings; UMAP + HDBSCAN con tamaño mínimo de 250 pasó de 35
  temas a 2. Las cifras del artículo son las de esta copia de los datos: para reproducirlas, usar estos `etiquetas_*.npy`
  en vez de regenerarlos.
- **Lo que no se regenera sin un LLM:** las respuestas de DeepSeek (secciones `Otras`, nombres de los temas, preguntas
  de evaluación) y las respuestas y juicios del RAG (`qwen2.5:14b` y `gemma2:9b` en Ollama, con una GPU de 12 GB).
