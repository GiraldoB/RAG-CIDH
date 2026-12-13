// Respuestas de ejemplo para ?ejemplo=…: cada estado se revisa sin GPU ni LLM.
// Los párrafos y metadatos son los reales (parrafos.parquet, chunks.parquet); la respuesta está escrita a mano
// y la página lo avisa.

export const PREGUNTA = "¿Qué ha dicho la Corte sobre el plazo razonable?";

const GENIE = {f: 1, doc_id: "883975093_sentencia", chunk_id: "883975093_sentencia_chunk_0060",
  titulo: "caso genie lacayo vs. nicaragua", fecha: "29 de enero de 1997", anio: 1997, tipo_sentencia: "fondo",
  seccion: "VII. RECOMENDACIONES", parte: "cuerpo", seccion_rag: "Fondo",
  parrafos: [[77, "El artículo 8.1 de la Convención también se refiere al plazo razonable. Este no es un concepto de sencilla definición. Se pueden invocar para precisarlo los elementos que ha señalado la Corte Europea de Derechos Humanos en varios fallos en los cuales se analizó este concepto, pues este artículo de la Convención Americana es equivalente en lo esencial, al 6 del Convenio Europeo para la Protección de Derechos Humanos y de las Libertades Fundamentales. De acuerdo con la Corte Europea, se deben tomar en cuenta tres elementos para determinar la razonabilidad del plazo en el cual se desarrolla el proceso: a) la complejidad del asunto; b) la actividad procesal del interesado; y c) la conducta de las autoridades judiciales (Ver entre otros, Eur. Court H.R., Motta judgment of 19 February 1991, Series A no. 195-A, párr. 30; Eur. Court H.R., Ruiz Mateos v. Spain judgment of 23 June 1993, Series A no. 262, párr. 30)."]]};

const SUAREZ = {f: 2, doc_id: "883975293_sentencia", chunk_id: "883975293_sentencia_chunk_0062",
  titulo: "caso suárez rosero vs. ecuador", fecha: "12 de noviembre de 1997", anio: 1997, tipo_sentencia: "fondo",
  seccion: "XII. VIOLACIÓN DEL ARTÍCULO 8.1, 8.2, 8.2.C, 8.2.D Y 8.2.E", parte: "cuerpo", seccion_rag: "Fondo",
  parrafos: [[72, "Esta Corte comparte el criterio de la Corte Europea de Derechos Humanos, la cual ha analizado en varios fallos el concepto de plazo razonable y ha dicho que se debe tomar en cuenta tres elementos para determinar la razonabilidad del plazo en el cual se desarrolla el proceso: a) la complejidad del asunto, b) la actividad procesal del interesado y c) la conducta de las autoridades judiciales (cf. Caso Genie Lacayo, Sentencia de 29 de enero de 1997. Serie C No. 30, párr 77; y Eur. Court H.R., Motta judgment of 19 February 1991, Series A No. 195-A, párr. 30; Eur. Court H.R., Ruiz Mateos v. Spain Judgment of 23 June 1993, Series A No. 262, párr. 30)."]]};

const titulo = (fr) => fr.titulo.replace(/(^|\s)(\S)/g, (m, a, b) => a + b.toUpperCase());   // como titulo_cita de rag/citas.py
const cita = (n, fr) => ({n, doc_id: fr.doc_id, caso: titulo(fr), fecha: fr.fecha, parrafo: fr.parrafos[0][0],
  texto: fr.parrafos[0][1], referencia: `Corte IDH. ${titulo(fr)}. Sentencia de ${fr.fecha}, párr. ${fr.parrafos[0][0]}.`});

const BASE = {
  respuesta: "La Corte considera que el plazo razonable del artículo 8.1 de la Convención no es un concepto de sencilla definición [1].\n\n" +
    "Para precisarlo toma de la Corte Europea tres elementos: la complejidad del asunto, la actividad procesal del interesado y la conducta de las autoridades judiciales [1] [2].",
  citas: [cita(1, GENIE), cita(2, SUAREZ)], fragmentos: [GENIE, SUAREZ], evidencia: "suficiente", advertencias: [],
  modelo: "el modelo local", filtros: {},
};

export const EJEMPLOS = {
  respuesta: BASE,
  filtros: {...BASE, filtros: {anio_min: 1997, anio_max: 1997, tipo_sentencia: "fondo", seccion: "Fondo"}},
  debil: {...BASE, evidencia: "debil"},
  advertencias: {...BASE, advertencias: ["Se quitó 1 cita que no correspondía a los fragmentos recuperados.",
    "La respuesta nombra casos que no están entre los fragmentos recuperados: pueden venir de la memoria del modelo; verifíquelos."]},
  vacio: {respuesta: "No encontré fragmentos de sentencias con esos filtros. Pruebe con menos filtros o con otras palabras.",
    citas: [], fragmentos: [], evidencia: "debil", advertencias: [], modelo: "", filtros: {anio_min: 1997, anio_max: 1997, seccion: "Hechos"}},
};
