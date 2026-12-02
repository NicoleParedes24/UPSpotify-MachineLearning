# Modelo TF-IDF + similitud coseno para busqueda y recomendacion
import re
import unicodedata

import nltk
import numpy as np
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer

# Pesos de la formula ponderada
PESO_COSENO  = 0.35
PESO_BM25    = 0.40
PESO_TITULO  = 0.10
PESO_ARTISTA = 0.10
PESO_GENERO  = 0.05

# Parametros BM25
BM25_K = 1.5
BM25_B = 0.75


# Stopwords en espanol e ingles + muletillas
nltk.download("stopwords", quiet=True)
STOP_ES = set(stopwords.words("spanish"))
STOP_EN = set(stopwords.words("english"))
MULETILLAS = {"oh", "eh", "ah", "uh", "ey", "yeah", "na", "la", "baby", "uoh", "ooh", "woah"}
STOPWORDS = STOP_ES | STOP_EN | MULETILLAS

STEMMERS = {"es": SnowballStemmer("spanish"), "en": SnowballStemmer("english")}


# Elimina tildes y diacriticos: á->a, é->e, ñ->n, etc.
def quitar_tildes(texto: str) -> str:
    return unicodedata.normalize('NFD', texto).encode('ascii', 'ignore').decode('utf-8')


# Idioma segun que stopwords aparecen mas
def detectar_idioma(palabras: list[str]) -> str:
    en = sum(p in STOP_EN for p in palabras)
    es = sum(p in STOP_ES for p in palabras)
    return "en" if en > es else "es"


# Separa el texto en palabras
def tokenizar(texto: str, quitar_stopwords: bool = True) -> list[str]:
    texto = quitar_tildes(texto or "")
    especiales = re.sub(r"[^A-Za-z0-9]+", " ", texto)
    palabras = especiales.lower().split()
    if quitar_stopwords:
        palabras = [p for p in palabras if p not in STOPWORDS and len(p) > 1]
    return palabras


# Tokeniza, quita stopwords y aplica stemming
def procesar_letra(texto: str) -> list[str]:
    texto = quitar_tildes(texto or "")
    todas = tokenizar(texto, quitar_stopwords=False)
    stemmer = STEMMERS[detectar_idioma(todas)]
    return [stemmer.stem(p) for p in todas if p not in STOPWORDS and len(p) > 1]


def jaccard(a: set, b: set) -> float:
    union = a | b
    return len(a & b) / len(union) if union else 0.0


class ModeloTFIDF:
    def __init__(self):
        self.canciones: list[dict] = []
        self.vocabulario: dict[str, int] = {}
        self.idf: np.ndarray | None = None
        self.matriz: np.ndarray | None = None
        self._conteos: np.ndarray | None = None   # conteos crudos para BM25
        self._longitudes: np.ndarray | None = None # longitud de cada doc
        self._avgdl: float = 0.0
        self.indice_por_id: dict[str, int] = {}
        self._tok_titulo: list[set] = []
        self._tok_artista: list[set] = []
        self._tok_genero: list[set] = []

    # Construye la matriz WTF-IDF de todas las canciones
    def construir(self, canciones: list[dict]) -> None:
        self.canciones = list(canciones)
        self.indice_por_id = {c["id"]: i for i, c in enumerate(self.canciones)}

        docs = [procesar_letra(c.get("letra", "")) for c in self.canciones]

        # Vocabulario: palabra -> columna
        self.vocabulario = {}
        for doc in docs:
            for p in doc:
                if p not in self.vocabulario:
                    self.vocabulario[p] = len(self.vocabulario)

        n_docs, n_terms = len(docs), len(self.vocabulario)

        # Matriz de conteos (bag of words)
        filas = np.concatenate([np.full(len(d), i) for i, d in enumerate(docs)]) if n_docs else np.array([], int)
        cols = np.array([self.vocabulario[p] for d in docs for p in d], dtype=int)
        conteos = np.zeros((n_docs, n_terms), dtype=np.float64)
        np.add.at(conteos, (filas.astype(int), cols), 1)

        wtf = self._wtf(conteos)

        # IDF = log10(N / df)
        df = (conteos > 0).sum(axis=0)
        self.idf = np.log10(n_docs / df)

        self.matriz = self._normalizar_filas(wtf * self.idf)

        # Guardar conteos y longitudes para BM25
        self._conteos   = conteos
        self._longitudes = conteos.sum(axis=1)
        self._avgdl      = float(self._longitudes.mean()) if n_docs else 1.0

        self._tok_titulo = [set(procesar_letra(c.get("titulo", ""))) for c in self.canciones]
        self._tok_artista = [set(tokenizar(c.get("artista", ""), False)) for c in self.canciones]
        self._tok_genero = [set(tokenizar(c.get("genero", ""), False)) for c in self.canciones]

    # WTF = 1 + log10(conteo)
    @staticmethod
    def _wtf(conteos: np.ndarray) -> np.ndarray:
        resultado = np.zeros_like(conteos, dtype=np.float64)
        hay = conteos > 0
        resultado[hay] = 1 + np.log10(conteos[hay])
        return resultado

    # Convierte cada fila en vector unitario
    @staticmethod
    def _normalizar_filas(m: np.ndarray) -> np.ndarray:
        normas = np.linalg.norm(m, axis=-1, keepdims=True)
        return np.divide(m, normas, out=np.zeros_like(m), where=normas > 0)

    # Vector WTF-IDF de la busqueda
    def vector_query(self, texto: str) -> np.ndarray:
        v = np.zeros(len(self.vocabulario))
        palabras = [p for p in procesar_letra(texto) if p in self.vocabulario]
        for p in palabras:
            v[self.vocabulario[p]] += 1
        return self._normalizar_filas(self._wtf(v) * self.idf)

    # Score BM25 para todos los documentos dado una query
    # Mide que tan bien la letra responde a la query sin penalizar letras largas
    def _bm25(self, query: str) -> np.ndarray:
        tokens_q = [p for p in procesar_letra(query) if p in self.vocabulario]
        if not tokens_q or self._conteos is None:
            return np.zeros(len(self.canciones))

        scores = np.zeros(len(self.canciones))
        score_max_teorico = 0.0

        for token in tokens_q:
            col   = self.vocabulario[token]
            tf    = self._conteos[:, col]
            idf_t = float(self.idf[col])
            norm  = 1 - BM25_B + BM25_B * (self._longitudes / self._avgdl)
            bm25_term = idf_t * (tf * (BM25_K + 1)) / (tf + BM25_K * norm)
            scores += bm25_term
            # Score maximo teorico: tf muy alto -> numerador se acerca a idf*(k+1)/1 = idf*(k+1)
            score_max_teorico += idf_t * (BM25_K + 1)

        # Normalizar por el maximo teorico y aplicar sqrt para amplificar scores medios
        # sin que ningun valor pueda superar 1.0
        if score_max_teorico > 0:
            scores = np.sqrt(scores / score_max_teorico)

        # Alternativa: normalizar por el maximo real del conjunto (mas conservador)
        # max_score = scores.max()
        # if max_score > 0:
        #     scores = scores / max_score

        return np.clip(scores, 0.0, 1.0)

    def _resumen(self, i: int, similitud: float) -> dict:
        c = self.canciones[i]
        return {
            "id": c["id"],
            "titulo": c.get("titulo", ""),
            "artista": c.get("artista", ""),
            "album": c.get("album", ""),
            "genero": c.get("genero", ""),
            "fragmento": c.get("fragmento", ""),
            "youtube_id": c.get("youtube_id", ""),
            "similitud": round(float(similitud), 4),
        }

    # Ordena por puntaje y devuelve las mejores
    def _top(self, puntajes: np.ndarray, top: int, excluir_idx: set[int]) -> list[dict]:
        orden = np.argsort(-puntajes)
        res = []
        for i in orden:
            if int(i) in excluir_idx or puntajes[i] <= 0:
                continue
            res.append(self._resumen(int(i), puntajes[i]))
            if len(res) == top:
                break
        return res

    # POST /search
    def buscar(self, query: str, top: int = 10) -> list[dict]:
        coseno = self.matriz @ self.vector_query(query)
        bm25   = self._bm25(query)

        q        = set(tokenizar(query, False))
        q_stem   = set(procesar_letra(query))
        j_titulo  = np.array([jaccard(q_stem, t) for t in self._tok_titulo])
        j_artista = np.array([jaccard(q, a)      for a in self._tok_artista])
        genero    = np.array([1.0 if g and g <= q else 0.0 for g in self._tok_genero])

        total = (
            PESO_COSENO  * coseno
          + PESO_BM25    * bm25
          + PESO_TITULO  * j_titulo
          + PESO_ARTISTA * j_artista
          + PESO_GENERO  * genero
        )
        return self._top(total, top, set())

    # POST /recommend
    def recomendar(self, id_cancion: str, excluir: list[str] | None = None, top: int = 3) -> list[dict]:
        if id_cancion not in self.indice_por_id:
            raise KeyError(id_cancion)
        i = self.indice_por_id[id_cancion]
        coseno = self.matriz @ self.matriz[i]
        excl = {self.indice_por_id[x] for x in (excluir or []) if x in self.indice_por_id} | {i}
        return self._top(coseno, top, excl)

    # POST /recommend/history
    def recomendar_historial(self, ids: list[str], top: int = 10) -> list[dict]:
        idx = [self.indice_por_id[x] for x in ids if x in self.indice_por_id]
        if not idx:
            return []
        promedio = self._normalizar_filas(self.matriz[idx].mean(axis=0))
        coseno = self.matriz @ promedio
        return self._top(coseno, top, set(idx))


modelo = ModeloTFIDF()
