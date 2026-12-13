"""Datos que pasan entre los módulos del RAG."""
from dataclasses import dataclass, field


@dataclass
class Fragmento:
    """Un chunk recuperado, expandido a sus párrafos. Es la unidad que ve el LLM como F1, F2…"""
    f: int                       # número de la etiqueta: 2 -> «F2»
    doc_id: str
    chunk_id: str
    titulo: str                  # como está en los datos, en minúsculas: «caso palamara iribarne vs. chile»
    fecha: str | None            # «22 de noviembre de 2005»
    anio: int | None
    tipo_sentencia: str | None
    seccion: str
    parte: str                   # «cuerpo» o «resolutivos»
    parrafos: list[tuple[int | None, str]]   # (número, texto); número None si el chunk no tiene párrafos numerados
    seccion_rag: str = ""        # clase de rag/secciones.py («Fondo», «Hechos»…); vacío = solo el título

    @property
    def numeros(self):
        return {n for n, _ in self.parrafos if n is not None}

    def texto_de(self, numero):
        return next((t for n, t in self.parrafos if n == numero), "")


@dataclass
class Cita:
    n: int                       # número con que aparece en la respuesta: [1]
    doc_id: str
    parrafo: int | None
    referencia: str              # «Corte IDH. Caso … Vs. … Sentencia de …, párr. 79.»
    texto: str                   # el párrafo citado, para mostrarlo en la interfaz


@dataclass
class Respuesta:
    respuesta: str               # texto final, con [1], [2]… y sin etiquetas inválidas
    citas: list[Cita] = field(default_factory=list)
    fragmentos: list[Fragmento] = field(default_factory=list)
    evidencia: str = "suficiente"            # o «debil» (compuerta de evidencia)
    advertencias: list[str] = field(default_factory=list)
    modelo: str = ""
