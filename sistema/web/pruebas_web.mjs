// Pruebas de vista.js sin navegador ni servidor: node rag/web/pruebas_web.mjs
import {escapar, filtrosDesde, chipsFiltros, textoConCitas, metaFuente, tarjeta, estadoDe, avisos, vistaResultado,
  vistaError, textoEspera, validarAnios, icono, vistaCasos, NOMBRES_TEMA} from "./vista.js";
import {EJEMPLOS} from "./ejemplos.js";

let n = 0;
function check(cond, msg) { if (!cond) throw new Error("FALLA: " + msg); n++; }

// Texto del servidor: siempre escapado
check(escapar('<b>"x"</b> & \'y\'') === "&lt;b&gt;&quot;x&quot;&lt;/b&gt; &amp; &#39;y&#39;", "escapar cubre los cinco caracteres");
const malicioso = textoConCitas('<img src=x onerror=alert(1)> [1]');
check(!malicioso.includes("<img") && malicioso.includes("&lt;img"), "la respuesta del modelo no inyecta HTML");

// Citas enlazadas
const html = textoConCitas("Primero [1].\n\nSegundo [1] [2].");
check((html.match(/<p>/g) || []).length === 2, "un párrafo HTML por bloque separado por línea en blanco");
check((html.match(/class="cita"/g) || []).length === 3, "cada [n] es un enlace");
check(html.includes('href="#fuente-2"') && html.includes(">[2]</a>"), "el enlace apunta a su tarjeta y muestra [n]");
check(!textoConCitas("Sin citas.").includes("class=\"cita\""), "un texto sin [n] no lleva enlaces");
check(textoConCitas("a\n\n\n\nb").split("<p>").length === 3, "las líneas en blanco de más no crean párrafos vacíos");

// Filtros: sin vacíos, números como números (el notebook busca el artículo como entero)
const f = filtrosDesde([["pregunta", "x"], ["estado", "perú"], ["anio_min", "1997"], ["anio_max", ""], ["articulo", "8"], ["seccion", " "]]);
check(JSON.stringify(f) === JSON.stringify({estado: "perú", anio_min: 1997, articulo: 8}), "filtrosDesde quita vacíos y convierte números");
check(chipsFiltros({estado: "perú", tipo_sentencia: "fondo"}).includes("Estado: Perú") &&
      chipsFiltros({estado: "perú", tipo_sentencia: "fondo"}).includes("Tipo: Fondo"), "los chips muestran nombre y valor con mayúscula");
check(chipsFiltros({}) === "", "sin filtros no hay chips");
const chip = chipsFiltros({articulo: 8});
check(chip.includes('data-quitar="articulo"') && chip.includes('aria-label="Quitar filtro Artículo: 8"'), "cada chip se quita con su × y la × tiene nombre");
check(validarAnios(1997, 2000) === "" && validarAnios(undefined, 2000) === "" && validarAnios(undefined, undefined) === "", "años válidos o vacíos: sin error");
check(validarAnios(2000, 1997).includes("no puede ser mayor"), "año inicial mayor que el final: error");
check(validarAnios(1950, undefined).includes("1987 a 2026") && validarAnios(undefined, 2030).includes("1987 a 2026"), "año fuera del rango: error");
check(icono("copiar").includes('href="#i-copiar"') && icono("copiar").includes('aria-hidden="true"'), "los iconos usan el sprite y se ocultan a lectores");

// Temas no supervisados: el filtro va como número y el chip muestra el nombre
check(filtrosDesde([["tema", "2"]]).tema === 2, "el tema va a la API como número");
NOMBRES_TEMA[2] = "Desaparición forzada de personas";
check(chipsFiltros({tema: 2}).includes("Tema: Desaparición forzada de personas"), "el chip del tema muestra su nombre");
const casos = vistaCasos({tema: 2, nombre: "Desaparición <b>", descripcion: "d"},
  [{titulo: "Caso A vs. Perú", estado: "Perú", anio: 2001, fraccion: 0.42}, {titulo: "Caso B", estado: "Chile", anio: null, fraccion: 0.1}]);
check((casos.match(/class="caso"/g) || []).length === 2 && casos.includes("42 %") && casos.includes("Perú · 2001"), "un renglón por caso con Estado, año y fracción");
check(!casos.includes("<b>") && casos.includes("no supervisado"), "el nombre del tema se escapa y se dice que es no supervisado");
check(vistaCasos({nombre: "x"}, []).includes("No hay casos"), "sin casos lo dice");

// Metadatos de la tarjeta
const base = EJEMPLOS.respuesta;
check(JSON.stringify(metaFuente(base.citas[0], base.fragmentos)) ===
      JSON.stringify(["Sentencia de fondo", "29 de enero de 1997", "Sección: Fondo · párr. 77"]), "meta: tipo, fecha, sección y párrafo");
const resolutivo = {n: 3, doc_id: "d", parrafo: 2, fecha: null};
check(metaFuente(resolutivo, [{doc_id: "d", parte: "resolutivos", parrafos: [[2, "x"]]}]).join() === "punto resolutivo 2",
      "un punto resolutivo no se llama párrafo");
check(metaFuente({n: 1, doc_id: "z", parrafo: 5}, []).join() === "párr. 5", "sin fragmento, solo el párrafo");
const t = tarjeta(base.citas[1], base.fragmentos);
check(t.includes('id="fuente-2"') && t.includes("Caso Suárez Rosero Vs. Ecuador") && t.includes("Esta Corte comparte"),
      "la tarjeta lleva id, caso y el párrafo literal");
check(t.includes('data-copiar="Corte IDH. Caso Suárez Rosero Vs. Ecuador. Sentencia de 12 de noviembre de 1997, párr. 72."'),
      "Copiar cita usa la referencia completa");
check(!tarjeta({...base.citas[0], referencia: ""}, base.fragmentos).includes("data-copiar"), "sin referencia no hay botón de copiar");
check(t.includes('aria-controls="fuente-2-cuerpo"') && t.includes('id="fuente-2-cuerpo"') && t.includes('aria-expanded="true"'),
      "el título de la tarjeta abre y cierra su cuerpo (acordeón accesible)");
check(t.includes("data-volver") && /data-volver[^>]*hidden/.test(t), "Volver al texto empieza oculto");

// Estados
check(estadoDe(EJEMPLOS.respuesta) === "Respuesta" && estadoDe(EJEMPLOS.debil) === "Evidencia débil" &&
      estadoDe(EJEMPLOS.advertencias) === "Advertencias" && estadoDe(EJEMPLOS.vacio) === "Sin resultados", "estadoDe distingue los cuatro casos");
check(avisos(EJEMPLOS.respuesta) === "", "una respuesta normal no lleva avisos");
check(avisos(EJEMPLOS.debil).includes("no respalda con claridad"), "evidencia débil: aviso ámbar");
check((avisos({...EJEMPLOS.advertencias, evidencia: "debil"}).match(/aviso--ambar/g) || []).length === 2, "débil y con advertencias: dos avisos");
const debil = vistaResultado(EJEMPLOS.debil).html;
check(debil.indexOf("aviso--ambar") < debil.indexOf("respuesta__texto") && debil.includes("fuente-1"),
      "con evidencia débil la respuesta y las fuentes se muestran debajo del aviso");
check(vistaResultado(EJEMPLOS.respuesta).html.includes("2 sentencias · 2 párrafos"), "resumen de fuentes en plural");
check(vistaResultado({...base, citas: [base.citas[0]]}).html.includes("1 sentencia · 1 párrafo"), "resumen de fuentes en singular");
check(vistaResultado({...base, citas: []}).html.includes("no cita ningún párrafo"), "respuesta sin citas lo dice");
const vacio = vistaResultado(EJEMPLOS.vacio).html;
check(vacio.includes("con esos filtros") && vacio.includes("data-limpiar"), "sin resultados con filtros: ofrece limpiarlos");
const vacioSin = vistaResultado({...EJEMPLOS.vacio, filtros: {}}).html;
check(vacioSin.includes("para esta pregunta") && !vacioSin.includes("data-limpiar"), "sin resultados ni filtros: no ofrece limpiar");
check(vistaError("<x>").includes("&lt;x&gt;") && vistaError("e").includes("data-reintentar"), "el error se escapa y ofrece reintentar");
check(!textoEspera(14).includes("primera consulta") && textoEspera(15).includes("primera consulta"), "el aviso de la primera carga sale a los 15 s");

console.log(`OK: ${n} comprobaciones`);
