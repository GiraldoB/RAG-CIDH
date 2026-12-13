// Funciones puras que arman el HTML de cada estado. No tocan el DOM: se prueban con node (pruebas_web.mjs).

// Valores reales de los filtros (chunks.parquet y CLASES_SECCION de la clasificación)
export const ESTADOS = ["argentina", "barbados", "bolivia", "brasil", "chile", "colombia", "costa rica", "ecuador",
  "el salvador", "guatemala", "haití", "honduras", "méxico", "nicaragua", "panamá", "paraguay", "perú",
  "república dominicana", "surinam", "trinidad y tobago", "uruguay", "venezuela"];
export const TIPOS = ["fondo", "excepciones preliminares", "reparaciones", "interpretación", "competencia", "otra"];
export const SECCIONES = ["Hechos", "Prueba", "Fondo", "Reparaciones", "Excepciones preliminares", "Puntos resolutivos", "Otra"];
// Temas no supervisados (NMF) por número -> nombre; app.js lo llena con GET /temas
export const NOMBRES_TEMA = {};
export const ANIO_MIN = 1987, ANIO_MAX = 2026;   // años del corpus (chunks.parquet)
const NOMBRES = {estado: "Estado", anio_min: "Desde", anio_max: "Hasta", tipo_sentencia: "Tipo", articulo: "Artículo", seccion: "Sección", tema: "Tema"};
const NUMERICOS = ["anio_min", "anio_max", "articulo", "tema"];

export const escapar = (s) => String(s ?? "").replace(/[&<>"']/g,
  (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
export const mayuscula = (s) => (s ? s[0].toUpperCase() + s.slice(1) : s);
const plural = (n, uno, varios) => `${n} ${n === 1 ? uno : varios}`;

/** Icono del juego de index.html (<symbol id="i-…">). Decorativo: el texto del control lo nombra. */
export const icono = (nombre) => `<svg class="icono" aria-hidden="true" focusable="false"><use href="#i-${nombre}"></use></svg>`;

/** Pares (nombre, valor) de un formulario -> filtros de la API: sin vacíos y con los números como números. */
export function filtrosDesde(pares) {
  const filtros = {};
  for (const [k, v] of pares) {
    if (k === "pregunta" || String(v).trim() === "") continue;
    filtros[k] = NUMERICOS.includes(k) ? Number(v) : String(v).trim();
  }
  return filtros;
}

/** "" si los años sirven; si no, el mensaje que se muestra junto a los campos. */
export function validarAnios(desde, hasta) {
  const fuera = (a) => a !== undefined && a !== null && a !== "" && (Number(a) < ANIO_MIN || Number(a) > ANIO_MAX);
  if (fuera(desde) || fuera(hasta)) return `Los años van de ${ANIO_MIN} a ${ANIO_MAX}.`;
  if (desde && hasta && Number(desde) > Number(hasta)) return "El año inicial no puede ser mayor que el final.";
  return "";
}

const valorChip = (k, v) => (k === "estado" || k === "tipo_sentencia" ? mayuscula(v) : k === "tema" ? NOMBRES_TEMA[v] ?? v : v);

/** Un chip por filtro activo, con su botón para quitarlo. */
export function chipsFiltros(filtros) {
  return Object.entries(filtros || {}).map(([k, v]) => {
    const nombre = NOMBRES[k] ?? k, texto = `${nombre}: ${valorChip(k, v)}`;
    return `<span class="chip chip--activo">${escapar(texto)}<button type="button" class="chip__quitar" data-quitar="${escapar(k)}"
      aria-label="Quitar filtro ${escapar(texto)}">${icono("cerrar")}</button></span>`;
  }).join("");
}

/** Texto del modelo -> párrafos HTML con cada [n] convertido en enlace a su tarjeta. */
export function textoConCitas(texto) {
  return escapar(texto).split(/\n{2,}/).filter((p) => p.trim()).map((p) => "<p>" + p.replace(/\n/g, "<br>")
    .replace(/\s?\[(\d+)\]/g, (_, n) => ` <a class="cita" href="#fuente-${n}" data-n="${n}" aria-label="Fuente ${n}">[${n}]</a>`) + "</p>").join("");
}

/** Metadatos de la tarjeta: el tipo y la sección salen del fragmento que contiene el párrafo citado. */
export function metaFuente(cita, fragmentos) {
  const del = (fragmentos || []).filter((f) => f.doc_id === cita.doc_id);
  const fr = del.find((f) => (f.parrafos || []).some(([n]) => n === cita.parrafo)) || del[0] || {};
  const donde = cita.parrafo == null ? "" : fr.parte === "resolutivos" ? `punto resolutivo ${cita.parrafo}` : `párr. ${cita.parrafo}`;
  return [fr.tipo_sentencia && `Sentencia de ${fr.tipo_sentencia}`, cita.fecha,
          [fr.seccion_rag && `Sección: ${fr.seccion_rag}`, donde].filter(Boolean).join(" · ")].filter(Boolean);
}

export function tarjeta(cita, fragmentos) {
  const n = cita.n, meta = metaFuente(cita, fragmentos).map((m) => `<span>${escapar(m)}</span>`).join("");
  return `<article class="fuente" id="fuente-${n}" data-n="${n}" tabindex="-1" aria-labelledby="fuente-${n}-titulo">
  <h3 class="fuente__titulo"><button type="button" class="fuente__alternar" id="fuente-${n}-titulo" aria-expanded="true" aria-controls="fuente-${n}-cuerpo">
    <span class="fuente__n">[${n}]</span> <span class="fuente__caso">${escapar(cita.caso || cita.doc_id)}</span><span class="fuente__signo" aria-hidden="true"></span></button></h3>
  <div class="fuente__cuerpo" id="fuente-${n}-cuerpo">
    <p class="fuente__meta">${meta}</p>
    <blockquote class="fuente__texto">${escapar(cita.texto || "(sin texto)")}</blockquote>
    <div class="fuente__acciones">
      <button type="button" class="enlace" data-ver aria-expanded="false">Ver párrafo completo</button>
      ${cita.referencia ? `<button type="button" class="enlace enlace--vino" data-copiar="${escapar(cita.referencia)}">${icono("copiar")}<span>Copiar cita</span></button>` : ""}
    </div>
    <button type="button" class="enlace fuente__volver" data-volver hidden>${icono("arriba")}Volver al texto</button>
  </div>
</article>`;
}

/** Etiqueta del estado para la ruta «Consulta / …». */
export function estadoDe(datos) {
  if (!datos.fragmentos || datos.fragmentos.length === 0) return "Sin resultados";
  if (datos.evidencia === "debil") return "Evidencia débil";
  if ((datos.advertencias || []).length) return "Advertencias";
  return "Respuesta";
}

const aviso = (titulo, cuerpo) => `<div class="aviso aviso--ambar" role="note">${icono("alerta")}
  <div><p class="aviso__titulo">${titulo}</p>${cuerpo}</div></div>`;

export function avisos(datos) {
  const html = [];
  if (datos.evidencia === "debil") html.push(aviso("El corpus no respalda con claridad esta pregunta",
    "<p>Los fragmentos recuperados se parecen poco a la pregunta. Revisa la respuesta y los párrafos citados antes de usarla.</p>"));
  if ((datos.advertencias || []).length) html.push(aviso("Revisa antes de usar esta respuesta",
    `<ul>${datos.advertencias.map((a) => `<li>${escapar(a)}</li>`).join("")}</ul>`));
  return html.join("");
}

export function vistaRespuesta(datos) {
  const citas = datos.citas || [];
  const sentencias = new Set(citas.map((c) => c.doc_id)).size;
  const fuentes = citas.length
    ? `<p class="fuentes__resumen">${plural(sentencias, "sentencia", "sentencias")} · ${plural(citas.length, "párrafo", "párrafos")}</p>
       <div class="fuentes__lista">${citas.map((c) => tarjeta(c, datos.fragmentos)).join("")}</div>`
    : `<p class="fuentes__resumen">La respuesta no cita ningún párrafo concreto.</p>`;
  return `${avisos(datos)}<div class="respuesta">
  <div class="respuesta__cuerpo"><h2 class="etiqueta" id="resultado-titulo" tabindex="-1">Respuesta</h2>
    <div class="respuesta__texto">${textoConCitas(datos.respuesta || "")}</div>
    <p class="nota">Redactada por ${escapar(datos.modelo || "el modelo")} con ${plural(datos.fragmentos.length, "fragmento recuperado", "fragmentos recuperados")}. Comprueba cada cita en su párrafo.</p></div>
  <aside class="fuentes" aria-labelledby="fuentes-titulo"><h2 id="fuentes-titulo">Fuentes</h2>${fuentes}</aside>
</div>`;
}

export function vistaVacio(datos) {
  const conFiltros = Object.keys(datos.filtros || {}).length > 0;
  return `<div class="estado">
  <p class="etiqueta">Sin fragmentos recuperados</p>
  <h2 id="resultado-titulo" tabindex="-1">${conFiltros ? "No encontré fragmentos con esos filtros" : "No encontré fragmentos para esta pregunta"}</h2>
  <p>${conFiltros ? "Prueba a ampliar los años, cambiar la sección o quitar filtros." : "Prueba con otras palabras."}
     Sin fragmentos, no se genera una respuesta ni se añaden citas.</p>
  ${conFiltros ? `<button class="boton" type="button" data-limpiar>Limpiar filtros ${icono("flecha")}</button>` : ""}
  <p class="nota nota--separada">Que no haya resultados no implica que la Corte no se haya pronunciado sobre el tema.</p>
</div>`;
}

export function vistaError(mensaje) {
  return `<div class="estado" role="alert">
  <p class="etiqueta">Error</p>
  <h2 id="resultado-titulo" tabindex="-1">No se pudo responder</h2>
  <p class="estado__detalle">${escapar(mensaje)}</p>
  <p>El servidor del modelo puede estar apagado u ocupado. La primera consulta carga los índices y puede tardar cerca de un minuto.</p>
  <button class="boton" type="button" data-reintentar>Reintentar</button>
</div>`;
}

export function textoEspera(segundos) {
  return `Buscando en las sentencias y redactando la respuesta… ${segundos} s` +
    (segundos >= 15 ? ". La primera consulta carga los índices y puede tardar cerca de un minuto." : "");
}

/** Esqueleto con la forma real: párrafos de la respuesta y tarjetas con título, metadatos y texto. */
export function vistaEspera() {
  const rayas = (clases) => clases.map((c) => `<span class="raya ${c}"></span>`).join("");
  const tarjetaVacia = `<div class="esqueleto-tarjeta">${rayas(["raya--titulo", "raya--meta", "raya--meta raya--corta"])}<span class="esqueleto-tarjeta__linea"></span>${rayas(["", "", "raya--media"])}</div>`;
  return `<div class="espera" aria-busy="true">
  <p class="espera__texto" id="espera-texto">${textoEspera(0)}</p>
  <div class="respuesta" aria-hidden="true">
    <div><p class="etiqueta">Respuesta</p>${rayas(["raya--texto", "raya--texto", "raya--texto raya--media", "raya--hueco", "raya--texto", "raya--texto raya--corta"])}</div>
    <div class="fuentes fuentes--esqueleto"><p class="etiqueta">Fuentes</p>${tarjetaVacia}${tarjetaVacia}</div>
  </div>
</div>`;
}

/** HTML del resultado y etiqueta de estado para una respuesta de la API. */
export function vistaResultado(datos) {
  const estado = estadoDe(datos);
  return {estado, html: estado === "Sin resultados" ? vistaVacio(datos) : vistaRespuesta(datos)};
}

/** Explorar sin consulta: los casos de un tema (GET /temas/{t}/casos), del más centrado en el tema al menos. */
export function vistaCasos(tema, casos) {
  const filas = casos.map((c) => `<li class="caso"><span class="caso__titulo">${escapar(c.titulo)}</span>
    <span class="caso__meta">${escapar([c.estado, c.anio].filter(Boolean).join(" · "))} · ${Math.round(c.fraccion * 100)} % de Hechos y Fondo en el tema</span></li>`).join("");
  return `<div class="respuesta respuesta--casos"><div class="respuesta__cuerpo">
  <h2 class="etiqueta" id="resultado-titulo" tabindex="-1">Tema: ${escapar(tema.nombre)}</h2>
  <p>${escapar(tema.descripcion || "")}</p>
  <p class="nota">${plural(casos.length, "caso", "casos")}. Los temas los encontró un modelo no supervisado (NMF) sin etiquetas; el nombre lo puso un LLM y lo revisó el equipo. Escribe una consulta para buscar solo dentro de este tema.</p>
  ${casos.length ? `<ol class="casos">${filas}</ol>` : "<p>No hay casos de este tema con esos filtros.</p>"}</div></div>`;
}
