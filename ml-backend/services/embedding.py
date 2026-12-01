# Modelo de Embeddings con Google Gemini + similitud coseno en NumPy (Sebas)
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

MODELO_EMBEDDING = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "768"))
TAMANO_LOTE_API = 25
CACHE_LOCAL_PATH = Path(__file__).parent.parent / ".embeddings_cache.npz"

_cliente_gemini: Optional[genai.Client] = None


def construir_texto_cancion(cancion: dict) -> str:
    """Combina metadatos y letra para generar el embedding de una cancion."""
    return (
        f"Titulo: {cancion.get('titulo', '')} | "
        f"Artista: {cancion.get('artista', '')} | "
        f"Album: {cancion.get('album', '')} | "
        f"Genero: {cancion.get('genero', '')}\n"
        f"Letra: {cancion.get('letra', '')}"
    )


def obtener_cliente() -> genai.Client:
    """Inicializa el cliente de Google GenAI una sola vez."""
    global _cliente_gemini
    if _cliente_gemini is None:
        api_key = os.getenv("LLM_API_KEY") or os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "Falta configurar LLM_API_KEY (o GEMINI_API_KEY) en ml-backend/.env"
            )
        _cliente_gemini = genai.Client(api_key=api_key)
    return _cliente_gemini


def _llamar_embed_con_reintento(
    contents,
    task_type: str,
    max_reintentos: int = 4,
):
    """Llama a client.models.embed_content con reintento ante limites de cuota (429)."""
    cliente = obtener_cliente()
    config = types.EmbedContentConfig(
        task_type=task_type,
        output_dimensionality=EMBEDDING_DIM,
    )
    espera = 2.0
    for intento in range(max_reintentos):
        try:
            return cliente.models.embed_content(
                model=MODELO_EMBEDDING,
                contents=contents,
                config=config,
            )
        except Exception as exc:
            msg = str(exc)
            es_rate_limit = "429" in msg or "RESOURCE_EXHAUSTED" in msg
            if es_rate_limit and intento < max_reintentos - 1:
                time.sleep(espera)
                espera *= 2
                continue
            raise


def generar_embedding(texto: str, task_type: str = "RETRIEVAL_QUERY") -> np.ndarray:
    """Genera el vector de embedding (float32) de un texto con Gemini."""
    resp = _llamar_embed_con_reintento(texto, task_type=task_type)
    return np.asarray(resp.embeddings[0].values, dtype=np.float32)


def generar_embeddings_lote(
    textos: List[str],
    task_type: str = "RETRIEVAL_DOCUMENT",
) -> List[List[float]]:
    """Genera embeddings en lotes usando Gemini y devuelve listas de floats."""
    resultados: List[List[float]] = []
    for inicio in range(0, len(textos), TAMANO_LOTE_API):
        lote = textos[inicio : inicio + TAMANO_LOTE_API]
        resp = _llamar_embed_con_reintento(lote, task_type=task_type)
        for emb in resp.embeddings:
            resultados.append(np.asarray(emb.values, dtype=np.float32).tolist())
    return resultados


def similitud_coseno(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Calcula la similitud coseno entre dos vectores usando NumPy."""
    norm_a = float(np.linalg.norm(vec_a))
    norm_b = float(np.linalg.norm(vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


class ModeloEmbeddings:
    def __init__(self):
        self.canciones: List[dict] = []
        self.matriz: Optional[np.ndarray] = None
        self.indice_por_id: Dict[str, int] = {}

    @staticmethod
    def _normalizar_filas(m: np.ndarray) -> np.ndarray:
        normas = np.linalg.norm(m, axis=-1, keepdims=True)
        return np.divide(m, normas, out=np.zeros_like(m, dtype=np.float32), where=normas > 0)

    @staticmethod
    def _clave_cancion(c: dict) -> str:
        return f"{c.get('titulo', '').strip().lower()}|{c.get('artista', '').strip().lower()}"

    @staticmethod
    def _etiqueta_modelo() -> str:
        return f"{MODELO_EMBEDDING}:{EMBEDDING_DIM}"

    @classmethod
    def _cargar_cache_disco(cls) -> Dict[str, np.ndarray]:
        if not CACHE_LOCAL_PATH.is_file():
            return {}
        try:
            data = np.load(CACHE_LOCAL_PATH, allow_pickle=False)
            if str(data["modelo"].item()) != cls._etiqueta_modelo():
                return {}
            claves = data["claves"].tolist()
            matriz = data["matriz"].astype(np.float32)
            return {k: matriz[i] for i, k in enumerate(claves)}
        except Exception:
            return {}

    @classmethod
    def _guardar_cache_disco(cls, claves: List[str], matriz: np.ndarray) -> None:
        try:
            np.savez_compressed(
                CACHE_LOCAL_PATH,
                modelo=np.array(cls._etiqueta_modelo()),
                claves=np.array(claves),
                matriz=matriz.astype(np.float32),
            )
        except Exception:
            pass

    # Construye la matriz de embeddings (usa vector_embedding de Mongo si coincide en dimension;
    # si no, usa cache local o los calcula con Gemini)
    def construir(self, canciones: List[dict], usar_cache_disco: bool = True) -> None:
        self.canciones = [
            {
                "id": c["id"],
                "titulo": c.get("titulo", ""),
                "artista": c.get("artista", ""),
                "album": c.get("album", ""),
                "genero": c.get("genero", ""),
                "fragmento": c.get("fragmento", ""),
                "youtube_id": c.get("youtube_id", ""),
            }
            for c in canciones
        ]
        self.indice_por_id = {c["id"]: i for i, c in enumerate(self.canciones)}

        if not canciones:
            self.matriz = None
            return

        cache = self._cargar_cache_disco() if usar_cache_disco else {}
        vectores: List[Optional[np.ndarray]] = []
        faltantes_idx: List[int] = []
        faltantes_textos: List[str] = []
        claves: List[str] = []

        for i, c in enumerate(canciones):
            clave = self._clave_cancion(c)
            claves.append(clave)
            vec_db = c.get("vector_embedding")

            if isinstance(vec_db, list) and len(vec_db) == EMBEDDING_DIM:
                vectores.append(np.asarray(vec_db, dtype=np.float32))
            elif clave in cache:
                vectores.append(cache[clave])
            else:
                vectores.append(None)
                faltantes_idx.append(i)
                faltantes_textos.append(construir_texto_cancion(c))

        if faltantes_textos:
            nuevos = generar_embeddings_lote(faltantes_textos, task_type="RETRIEVAL_DOCUMENT")
            for idx, vec_list in zip(faltantes_idx, nuevos):
                vectores[idx] = np.asarray(vec_list, dtype=np.float32)

        matriz_bruta = np.vstack(vectores).astype(np.float32)

        if faltantes_textos and usar_cache_disco:
            self._guardar_cache_disco(claves, matriz_bruta)

        self.matriz = self._normalizar_filas(matriz_bruta)

    def _resumen(self, i: int, similitud: float) -> dict:
        c = self.canciones[i]
        return {
            "id": c["id"],
            "titulo": c["titulo"],
            "artista": c["artista"],
            "album": c["album"],
            "genero": c["genero"],
            "fragmento": c["fragmento"],
            "youtube_id": c["youtube_id"],
            "similitud": round(float(similitud), 4),
        }

    def _top(self, puntajes: np.ndarray, top: int, excluir_idx: set[int]) -> List[dict]:
        orden = np.argsort(-puntajes)
        res = []
        for i in orden:
            idx = int(i)
            if idx in excluir_idx:
                continue
            res.append(self._resumen(idx, puntajes[idx]))
            if len(res) == top:
                break
        return res

    # POST /search/ai
    def buscar(self, query: str, top: int = 10) -> List[dict]:
        if self.matriz is None:
            return []
        q_vec = self._normalizar_filas(generar_embedding(query, task_type="RETRIEVAL_QUERY"))
        coseno = self.matriz @ q_vec
        return self._top(coseno, top, set())

    # POST /recommend/ai
    def recomendar(
        self,
        id_cancion: str,
        excluir: Optional[List[str]] = None,
        top: int = 3,
    ) -> List[dict]:
        if self.matriz is None or id_cancion not in self.indice_por_id:
            raise KeyError(id_cancion)
        i = self.indice_por_id[id_cancion]
        coseno = self.matriz @ self.matriz[i]
        excl = {self.indice_por_id[x] for x in (excluir or []) if x in self.indice_por_id} | {i}
        return self._top(coseno, top, excl)

    # POST /recommend/history/ai
    def recomendar_historial(self, ids: List[str], top: int = 10) -> List[dict]:
        if self.matriz is None:
            return []
        idx = [self.indice_por_id[x] for x in ids if x in self.indice_por_id]
        if not idx:
            return []
        promedio = self._normalizar_filas(self.matriz[idx].mean(axis=0))
        coseno = self.matriz @ promedio
        return self._top(coseno, top, set(idx))


modelo_ai = ModeloEmbeddings()
