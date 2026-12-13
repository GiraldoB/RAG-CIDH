"""Configuración del RAG. Cada valor se puede cambiar con una variable de entorno, sin tocar código."""
import os
from dataclasses import dataclass, field
from pathlib import Path


def _env(nombre, defecto, tipo=str):
    valor = os.environ.get(nombre)
    return defecto if valor in (None, "") else tipo(valor)


@dataclass
class Config:
    # Datos
    base: Path = field(default_factory=lambda: Path(_env("CORTEIDH_BASE", str(Path(__file__).resolve().parents[1]))))
    notebook: str = field(default_factory=lambda: _env("RAG_NOTEBOOK", "proyecto_corregido.ipynb"))
    # Recuperación y contexto (los valores marcados «validar» se validan en desarrollo)
    n_candidatos: int = field(default_factory=lambda: _env("RAG_N_CANDIDATOS", 40, int))
    k_fragmentos: int = field(default_factory=lambda: _env("RAG_K_FRAGMENTOS", 8, int))           # validar
    max_por_caso: int = field(default_factory=lambda: _env("RAG_MAX_POR_CASO", 2, int))           # validar
    contexto_max_tokens: int = field(default_factory=lambda: _env("RAG_CONTEXTO_MAX_TOKENS", 5000, int))
    umbral_evidencia: float = field(default_factory=lambda: _env("RAG_UMBRAL_EVIDENCIA", 0.0, float))  # 0 = desactivada
    reordenador: str = field(default_factory=lambda: _env("RAG_REORDENADOR", ""))                 # vacío = sin reordenar
    # Generador: cualquier servidor compatible con OpenAI (Ollama, LM Studio, vLLM, proveedores comerciales)
    llm_url: str = field(default_factory=lambda: _env("RAG_LLM_URL", "http://localhost:11434/v1"))
    llm_modelo: str = field(default_factory=lambda: _env("RAG_LLM_MODELO", "qwen2.5:14b"))        # local, con Ollama
    llm_clave: str = field(default_factory=lambda: _env("RAG_LLM_CLAVE", ""))
    llm_temperatura: float = field(default_factory=lambda: _env("RAG_LLM_TEMPERATURA", 0.0, float))
    llm_max_tokens: int = field(default_factory=lambda: _env("RAG_LLM_MAX_TOKENS", 900, int))

    @property
    def caracteristicas(self):
        return self.base / "procesado" / "caracteristicas"

    @property
    def secciones(self):
        return self.base / "procesado" / "rag" / "secciones_chunks.parquet"      # sistema/secciones.py

    @property
    def registro(self):
        return self.base / "procesado" / "rag" / "registro.jsonl"
