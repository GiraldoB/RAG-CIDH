// Conecta la página: formulario, filtros, llamada a POST /preguntar, espera, citas y ?ejemplo=….
import {ESTADOS, TIPOS, SECCIONES, NOMBRES_TEMA, vistaCasos, mayuscula, icono, filtrosDesde, validarAnios, chipsFiltros, vistaResultado,
  vistaError, vistaEspera, textoEspera} from "./vista.js";
import {EJEMPLOS, PREGUNTA} from "./ejemplos.js";

const $ = (s) => document.querySelector(s);
const form = $("#formulario"), pregunta = $("#pregunta"), resultado = $("#resultado"), boton = $("#consultar");
const movil = matchMedia("(max-width: 600px)");
let reloj = null, consultada = false, origenCita = null;

for (const [id, valores, mostrar] of [["#f-estado", ESTADOS, mayuscula], ["#f-tipo", TIPOS, mayuscula], ["#f-seccion", SECCIONES, (s) => s]])
  for (const v of valores) $(id).add(new Option(mostrar(v), v));
// Temas no supervisados: opciones del filtro y chips para explorar los casos de un tema sin escribir consulta
fetch("temas").then((r) => (r.ok ? r.json() : [])).then((temas) => {
  for (const t of temas) {
    NOMBRES_TEMA[t.tema] = t.nombre;
    $("#f-tema").add(new Option(`${t.nombre} (${t.casos})`, t.tema));
    const b = Object.assign(document.createElement("button"), {type: "button", className: "chip", textContent: t.nombre});
    b.addEventListener("click", () => explorarTema(t));
    $("#temas").append(b);
  }
}).catch(() => {});

async function explorarTema(t) {
  $("#f-tema").value = String(t.tema);
  const f = filtros(), q = new URLSearchParams();
  for (const k of ["estado", "anio_min", "anio_max"]) if (f[k] !== undefined) q.set(k, f[k]);
  $("#filtros-activos").innerHTML = chipsFiltros(f);
  mostrarConsulta(`Casos del tema «${t.nombre}»`, "Tema");
  try {
    const r = await fetch(`temas/${t.tema}/casos?${q}`);
    if (!r.ok) throw new Error(`El servidor respondió ${r.status}.`);
    terminar(vistaCasos(t, await r.json()), "Tema", true);
  } catch (error) {
    pintarError(error instanceof TypeError ? "No hubo respuesta del servidor." : error.message, true);
  }
}

const anunciar = (texto) => { $("#anuncio").textContent = ""; requestAnimationFrame(() => { $("#anuncio").textContent = texto; }); };
const filtros = () => filtrosDesde(new FormData(form));

// ── Filtros: panel lateral en escritorio, hoja a pantalla completa en móvil ──
function fondoInerte(si) {
  const activos = [$(".cabecera"), $(".pie"), resultado, ...[...$("#principal").children].filter((e) => !e.classList.contains("area"))];
  for (const e of activos) e.inert = si;
  document.body.classList.toggle("sin-desplazamiento", si);
}

function abrirFiltros(abrir) {
  document.body.classList.toggle("filtros-abiertos", abrir);
  $("#abrir-filtros").setAttribute("aria-expanded", String(abrir));
  fondoInerte(abrir && movil.matches);
  if (abrir) $("#f-estado").focus({preventScroll: !movil.matches});
}
const cerrarFiltros = () => { abrirFiltros(false); $("#abrir-filtros").focus(); };

function ponerFiltros(f) {
  for (const el of form.elements) if (el.name && el.name !== "pregunta") el.value = f[el.name] ?? "";
  $("#filtros-activos").innerHTML = chipsFiltros(f);
  mostrarErrorAnios("");
}

function mostrarErrorAnios(mensaje) {
  $("#error-anios").textContent = mensaje;
  for (const id of ["#f-anio-min", "#f-anio-max"]) {
    $(id).toggleAttribute("aria-invalid", Boolean(mensaje));
    if (mensaje) $(id).setAttribute("aria-describedby", "error-anios"); else $(id).removeAttribute("aria-describedby");
  }
}

// ── Resultado ──
function mostrarConsulta(texto, estado) {
  document.body.classList.add("con-consulta");
  $("#ruta-estado").textContent = estado;
  $("#titulo-consulta").textContent = texto;
  document.title = `${texto} · RAG-CIDH`;
  resultado.hidden = false;
}

function pararReloj() { clearInterval(reloj); reloj = null; }

function esperar() {
  const inicio = Date.now();
  resultado.innerHTML = vistaEspera();
  resultado.setAttribute("aria-busy", "true");
  boton.disabled = true;
  $("#consultar-texto").textContent = "Consultando…";
  pararReloj();
  reloj = setInterval(() => {
    const t = $("#espera-texto");
    if (t) t.textContent = textoEspera(Math.round((Date.now() - inicio) / 1000));
  }, 1000);
}

function terminar(html, estado, enfocar) {
  pararReloj();
  boton.disabled = false;
  $("#consultar-texto").textContent = "Consultar";
  $("#ruta-estado").textContent = estado;
  resultado.innerHTML = html;
  resultado.removeAttribute("aria-busy");
  resultado.classList.remove("resultado--entra");
  void resultado.offsetWidth;                      // reinicia la animación de entrada
  resultado.classList.add("resultado--entra");
  origenCita = null;
  ajustarAcordeon();
  anunciar(`Consulta terminada: ${estado.toLowerCase()}.`);
  if (enfocar) $("#resultado-titulo")?.focus({preventScroll: true});
}

const pintar = (datos, enfocar) => { const {estado, html} = vistaResultado(datos); terminar(html, estado, enfocar); };
const pintarError = (mensaje, enfocar) => terminar(vistaError(mensaje), "Error", enfocar);

async function consultar(evento) {
  evento?.preventDefault();
  const texto = pregunta.value.trim();
  if (!texto) { pregunta.focus(); return; }
  const f = filtros(), error = validarAnios(f.anio_min, f.anio_max);
  mostrarErrorAnios(error);
  if (error) { abrirFiltros(true); $("#f-anio-min").focus(); return; }
  if (movil.matches && document.body.classList.contains("filtros-abiertos")) abrirFiltros(false);
  $("#filtros-activos").innerHTML = chipsFiltros(f);
  mostrarConsulta(texto, "En curso");
  esperar();
  consultada = true;
  try {
    const r = await fetch("preguntar", {method: "POST", headers: {"Content-Type": "application/json"},
                                        body: JSON.stringify({pregunta: texto, ...f})});
    const datos = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(typeof datos.detail === "string" ? datos.detail : `El servidor respondió ${r.status}.`);
    pintar(datos, true);
  } catch (error) {
    pintarError(error instanceof TypeError ? "No hubo respuesta del servidor." : error.message, true);
  }
}

// ── Fuentes: acordeón en móvil, salto desde la cita y vuelta, resaltado cruzado ──
function abrirTarjeta(t, abrir) {
  const b = t.querySelector(".fuente__alternar");
  b.setAttribute("aria-expanded", String(abrir));
  t.querySelector(".fuente__cuerpo").hidden = !abrir;
}

function ajustarAcordeon() {
  for (const t of resultado.querySelectorAll(".fuente"))
    abrirTarjeta(t, !movil.matches || t.classList.contains("fuente--activa"));
}
movil.addEventListener("change", () => { ajustarAcordeon(); if (!movil.matches) fondoInerte(false); });

function irAFuente(cita) {
  resultado.querySelectorAll(".fuente--activa").forEach((x) => {
    x.classList.remove("fuente--activa");
    x.querySelector("[data-volver]").hidden = true;
  });
  const t = $(`#fuente-${cita.dataset.n}`);
  if (!t) return;
  origenCita = cita;
  t.classList.add("fuente--activa");
  abrirTarjeta(t, true);
  t.querySelector("[data-volver]").hidden = !movil.matches;
  t.scrollIntoView({block: movil.matches ? "start" : "nearest"});
  t.focus({preventScroll: true});
}

function senalar(objetivo, si) {
  const cita = objetivo.closest?.("a.cita"), tarjeta = objetivo.closest?.(".fuente");
  if (cita) $(`#fuente-${cita.dataset.n}`)?.classList.toggle("fuente--senalada", si);
  else if (tarjeta) resultado.querySelectorAll(`a.cita[data-n="${tarjeta.dataset.n}"]`).forEach((a) => a.classList.toggle("cita--senalada", si));
}
for (const [entra, sale] of [["pointerover", "pointerout"], ["focusin", "focusout"]]) {
  resultado.addEventListener(entra, (e) => senalar(e.target, true));
  resultado.addEventListener(sale, (e) => {
    const destino = e.relatedTarget, mismo = (sel) => destino && e.target.closest(sel) && destino.closest?.(sel) === e.target.closest(sel);
    if (!mismo("a.cita") && !mismo(".fuente")) senalar(e.target, false);
  });
}

async function copiar(b) {
  let ok = true;
  try { await navigator.clipboard.writeText(b.dataset.copiar); } catch { ok = false; }
  b.innerHTML = ok ? `${icono("visto")}<span>Cita copiada</span>` : `<span>No se pudo copiar</span>`;
  b.classList.toggle("enlace--hecho", ok);
  anunciar(ok ? "Cita copiada." : "No se pudo copiar la cita.");
  setTimeout(() => { b.innerHTML = `${icono("copiar")}<span>Copiar cita</span>`; b.classList.remove("enlace--hecho"); }, 2000);
}

// ── Eventos ──
form.addEventListener("submit", consultar);
pregunta.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); form.requestSubmit(); }
});
$("#abrir-filtros").addEventListener("click", () => abrirFiltros(!document.body.classList.contains("filtros-abiertos")));
$("#cerrar-filtros").addEventListener("click", cerrarFiltros);
$("#limpiar").addEventListener("click", () => ponerFiltros({}));
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && document.body.classList.contains("filtros-abiertos")) cerrarFiltros();
});
$("#filtros-activos").addEventListener("click", (e) => {
  const q = e.target.closest("[data-quitar]");
  if (!q) return;
  form.elements[q.dataset.quitar].value = "";
  $("#filtros-activos").innerHTML = chipsFiltros(filtros());
  if (consultada) form.requestSubmit(); else $("#abrir-filtros").focus();
});

resultado.addEventListener("click", (e) => {
  const cita = e.target.closest("a.cita"), ver = e.target.closest("[data-ver]"), cop = e.target.closest("[data-copiar]");
  const alternar = e.target.closest(".fuente__alternar"), volver = e.target.closest("[data-volver]");
  if (cita) { e.preventDefault(); irAFuente(cita); }
  else if (alternar) abrirTarjeta(alternar.closest(".fuente"), alternar.getAttribute("aria-expanded") !== "true");
  else if (ver) {
    const abierta = ver.closest(".fuente").classList.toggle("fuente--abierta");
    ver.setAttribute("aria-expanded", String(abierta));
    ver.textContent = abierta ? "Ver menos" : "Ver párrafo completo";
  } else if (cop) copiar(cop);
  else if (volver && origenCita) {
    volver.hidden = true;
    origenCita.scrollIntoView({block: "center"});
    origenCita.focus({preventScroll: true});
  } else if (e.target.closest("[data-limpiar]")) { ponerFiltros({}); form.requestSubmit(); }
  else if (e.target.closest("[data-reintentar]")) form.requestSubmit();
});

// ?ejemplo=respuesta|filtros|debil|advertencias|vacio|error|cargando: cada estado sin GPU ni LLM.
const ejemplo = new URLSearchParams(location.search).get("ejemplo");
if (ejemplo !== null) {
  $("#aviso-ejemplo").hidden = false;
  pregunta.value = PREGUNTA;
  const datos = EJEMPLOS[ejemplo] || (["error", "cargando"].includes(ejemplo) ? null : EJEMPLOS.respuesta);
  ponerFiltros(datos ? datos.filtros : {});
  mostrarConsulta(PREGUNTA, "En curso");
  if (ejemplo === "error") pintarError("El servidor respondió 500.", false);
  else if (ejemplo === "cargando") esperar();
  else pintar(datos, false);
  if (ejemplo === "filtros" && !movil.matches) abrirFiltros(true);
  if (datos && datos.citas.length > 1 && ["respuesta", "filtros"].includes(ejemplo)) {
    irAFuente($('a.cita[data-n="2"]'));
    window.scrollTo(0, 0);
  }
}
