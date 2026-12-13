"""Reordenador: cross-encoder multilingüe (desactivado por defecto).

El modelo se carga de forma perezosa: la descarga y el paso a fp16 ocurren en la primera llamada a `reordenar`
(o en `cargar()`). `reordenar` devuelve el mismo DataFrame de `Recuperador.candidatos` ordenado por
`puntaje_reordenador` y **conserva sus índices**: en el conjunto C las posiciones de los chunks son la clave de
las ganancias por párrafo, así que no se pueden regenerar.

Uso:
    from sistema.reordenador import Reordenador
    reordenado = Reordenador().reordenar(consulta, recuperador.candidatos(consulta), k=10)
"""
import pandas as pd

MODELO = "BAAI/bge-reranker-v2-m3"   # candidato de §2.4; cabe en la RTX 4070 junto con e5
MAX_TOKENS = 512                     # misma ventana que los embeddings de e5
LOTE = 32                            # 40 candidatos por consulta: dos lotes
COLUMNA_TEXTO = "texto_con_contexto"  # lo que se indexó con e5; si no está, se usa el texto del chunk


class Reordenador:
    """Cross-encoder consulta-fragmento con carga perezosa y fp16 cuando hay CUDA."""

    def __init__(self, modelo=MODELO, lote=LOTE):
        self.modelo = modelo
        self.lote = lote
        self._cross_encoder = None

    def cargar(self):
        """Descarga el modelo la primera vez y lo deja listo; en CUDA, en fp16."""
        if self._cross_encoder is None:
            import torch
            from sentence_transformers import CrossEncoder

            disp = "cuda" if torch.cuda.is_available() else "cpu"
            modelo = CrossEncoder(self.modelo, device=disp, max_length=MAX_TOKENS)
            if disp == "cuda":
                modelo.half()
            self._cross_encoder = modelo
        return self._cross_encoder

    def puntajes(self, consulta, textos):
        """Puntaje del cross-encoder para cada par (consulta, texto), en el orden recibido."""
        modelo = self.cargar()
        pares = [(consulta, str(t)) for t in textos]
        return modelo.predict(pares, batch_size=self.lote, show_progress_bar=False)

    def reordenar(self, consulta, candidatos, k=None):
        """Ordena `candidatos` por puntaje del cross-encoder y añade `puntaje_reordenador`.

        `candidatos` es el DataFrame de `Recuperador.candidatos` (40 filas). No se cambia ningún índice: el
        resultado se ordena y, si `k` no es None, se cortan las k primeras filas. Un DataFrame vacío se devuelve
        tal cual, con la columna añadida.
        """
        columna = COLUMNA_TEXTO if COLUMNA_TEXTO in candidatos.columns else "texto"
        if candidatos.empty:
            return candidatos.assign(puntaje_reordenador=pd.Series(dtype=float))
        res = candidatos.assign(puntaje_reordenador=self.puntajes(consulta, candidatos[columna]))
        res = res.sort_values("puntaje_reordenador", ascending=False, kind="stable")
        return res if k is None else res.head(k)
