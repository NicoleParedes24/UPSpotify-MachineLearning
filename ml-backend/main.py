from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from routers import search, recommend, songs
from services.embedding import modelo_ai
from services.mongo import coleccion_canciones
from services.tfidf import modelo


# Al arrancar: carga las canciones de Mongo y construye TF-IDF + Embeddings IA
@asynccontextmanager
async def lifespan(app: FastAPI):
    canciones = await coleccion_canciones.find({}, {"_id": 0}).to_list(None)
    modelo.construir(canciones)
    print(f"Modelo TF-IDF listo: {len(canciones)} canciones")

    # Solo construir embeddings si hay API key configurada
    import os
    if os.getenv("LLM_API_KEY") or os.getenv("GEMINI_API_KEY"):
        try:
            modelo_ai.construir(canciones)
            dim = modelo_ai.matriz.shape[1] if modelo_ai.matriz is not None else 0
            print(f"Modelo Embeddings IA listo: {len(canciones)} canciones (dim={dim})")
        except Exception as e:
            print(f"[ADVERTENCIA] Modelo IA no disponible: {e}")
    else:
        print("[INFO] Sin GEMINI_API_KEY — endpoints /ai deshabilitados hasta configurar la clave")
    yield


app = FastAPI(title="UPSpotify API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(search.router)
app.include_router(recommend.router)
app.include_router(songs.router)

@app.get("/")
def root():
    return {"status": "UPSpotify Backend funcionando"}
