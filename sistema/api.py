"""API del RAG con FastAPI: POST /preguntar y GET /salud.

El recuperador se construye en la primera pregunta que lo usa, nunca al importar el módulo ni al arrancar el
servidor: cargar BM25, e5 y el índice tarda cerca de un minuto y no debe retrasar /salud ni las pruebas.
"""
import mimetypes
import sys
import threading
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from . import responder
from .citas import titulo_cita
from .config import Config

CONFIG = Config()


class Pregunta(BaseModel):
    """Cuerpo de POST /preguntar: la pregunta y los filtros opcionales de Recuperador.candidatos."""

    pregunta: str = Field(..., min_length=1)
    estado: str | None = None
    anio_min: int | None = None
    anio_max: int | None = None
    tipo_sentencia: str | None = None
    articulo: int | None = None          # número de la Convención: el filtro lo busca en articulos_violados (enteros)
    seccion: str | None = None
    tema: int | None = None              # tema no supervisado (NMF): GET /temas da los números y nombres

    @field_validator("pregunta")
    @classmethod
    def _no_vacia(cls, valor):
        if not valor.strip():
            raise ValueError("la pregunta no puede estar vacía")
        return valor.strip()

    def filtros(self):
        """Solo los filtros presentes, en el orden de Recuperador.candidatos."""
        return {k: v for k, v in self.model_dump().items() if k != "pregunta" and v is not None}


class RecuperadorPerezoso:
    """Envuelve a Recuperador y lo construye en el primer uso real (una pregunta, no /salud)."""

    def __init__(self, config):
        self.config = config
        self._real = None
        self._candado = threading.Lock()

    @property
    def cargado(self):
        return self._real is not None

    def _cargar(self):
        with self._candado:
            if self._real is None:
                from .recuperador import Recuperador
                self._real = Recuperador(self.config)
            return self._real

    def __getattr__(self, nombre):
        return getattr(self._cargar(), nombre)


_recuperador = None


def obtener_recuperador():
    """El recuperador compartido por todas las peticiones; se carga una sola vez."""
    global _recuperador
    if _recuperador is None:
        _recuperador = RecuperadorPerezoso(CONFIG)
    return _recuperador


def _cita_json(cita, fragmentos):
    """Cita en la forma de §2.11: el caso y la fecha salen del fragmento del mismo doc_id."""
    fr = next((f for f in fragmentos if f.doc_id == cita.doc_id), None)
    return {"n": cita.n, "doc_id": cita.doc_id, "caso": titulo_cita(fr.titulo) if fr else "",
            "fecha": fr.fecha if fr else None, "parrafo": cita.parrafo, "texto": cita.texto, "referencia": cita.referencia}


def _respuesta_json(respuesta, filtros):
    """JSON de §2.11 a partir de sistema.tipos.Respuesta."""
    return {"respuesta": respuesta.respuesta,
            "citas": [_cita_json(c, respuesta.fragmentos) for c in respuesta.citas],
            "fragmentos": [asdict(fr) for fr in respuesta.fragmentos],
            "evidencia": respuesta.evidencia,
            "advertencias": list(respuesta.advertencias),
            "modelo": respuesta.modelo,
            "filtros": filtros}


WEB = Path(__file__).parent / "web"
mimetypes.add_type("font/woff2", ".woff2")   # Windows no siempre lo trae registrado
mimetypes.add_type("text/javascript", ".js")   # ni siempre lo asocia a JavaScript; los módulos ES lo exigen
app = FastAPI(title="RAG-CIDH", description="Preguntas jurídicas sobre las sentencias de la Corte IDH.")
app.mount("/web", StaticFiles(directory=WEB), name="web")   # estilos.css, app.js, vista.js, ejemplos.js


@app.post("/preguntar")
def preguntar(peticion: Pregunta):
    """Responde una pregunta con sus citas, fragmentos, evidencia, advertencias y modelo."""
    filtros = peticion.filtros()
    return _respuesta_json(responder.responder(peticion.pregunta, obtener_recuperador(), CONFIG, **filtros), filtros)


@app.get("/", include_in_schema=False)
def pagina():
    """La interfaz web (rag/web/index.html); con ?ejemplo=… muestra cada estado sin LLM."""
    return FileResponse(WEB / "index.html")


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    """Los navegadores lo piden aunque la página declare favicon.svg."""
    return FileResponse(WEB / "favicon.svg", media_type="image/svg+xml")


def _explorar():
    """temas/explorar.py del repositorio: los temas no supervisados y sus casos (sin cargar el recuperador)."""
    carpeta = str(CONFIG.base / "temas")
    if carpeta not in sys.path:
        sys.path.append(carpeta)
    import explorar
    return explorar


@app.get("/temas")
def temas():
    """Los temas que se ofrecen (los de formato no se muestran), con su número de casos, del más grande al menor."""
    t = _explorar().listar_temas()
    return [{"tema": int(f.tema), "nombre": f.nombre, "descripcion": f.descripcion, "casos": int(f.casos)}
            for f in t.itertuples()]


@app.get("/temas/{tema}/casos")
def casos_de_tema(tema: int, estado: str | None = None, anio_min: int | None = None, anio_max: int | None = None):
    """Explorar sin escribir una consulta: los casos de un tema, del más centrado en él al menos."""
    c = _explorar().casos_por_tema(tema, estado=estado, desde=anio_min, hasta=anio_max)
    return [{"caso_id": f.caso_id, "titulo": titulo_cita(str(f.titulo).lower()), "estado": f.estado,
             "anio": None if f.anio != f.anio else int(f.anio), "fragmentos": int(f.n), "fraccion": round(float(f.frac), 3)}
            for f in c.itertuples()]


@app.get("/salud")
def salud():
    """Comprueba que el servicio responde e informa el modelo configurado."""
    return {"estado": "ok", "modelo": CONFIG.llm_modelo}
