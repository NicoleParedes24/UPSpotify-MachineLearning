from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from routers import search, recommend, songs
from services.mongo import coleccion_canciones
from services.tfidf import modelo


# Al arrancar: carga las canciones de Mongo y construye la matriz TF-IDF
@asynccontextmanager
async def lifespan(app: FastAPI):
    canciones = await coleccion_canciones.find({}, {"_id": 0, "vector_embedding": 0}).to_list(None)
    modelo.construir(canciones)
    print(f"Modelo TF-IDF listo: {len(canciones)} canciones")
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
