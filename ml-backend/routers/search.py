from typing import List

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from models.cancion import CancionResumen
from services.tfidf import modelo

router = APIRouter(tags=["TF-IDF"])


class BusquedaRequest(BaseModel):
    query: str


class RecomendarRequest(BaseModel):
    id: str
    excluir: List[str] = []


class HistorialRequest(BaseModel):
    ids: List[str]


# Top 10 canciones para un texto
@router.post("/search", response_model=List[CancionResumen])
async def search(body: BusquedaRequest):
    if not body.query.strip():
        raise HTTPException(status_code=400, detail="La busqueda esta vacia")
    return modelo.buscar(body.query, top=10)


# 3 canciones parecidas a una cancion
@router.post("/recommend", response_model=List[CancionResumen])
async def recommend(body: RecomendarRequest):
    try:
        return modelo.recomendar(body.id, body.excluir, top=3)
    except KeyError:
        raise HTTPException(status_code=404, detail="Cancion no encontrada")


# Sugerencias segun el historial
@router.post("/recommend/history", response_model=List[CancionResumen])
async def recommend_history(body: HistorialRequest):
    return modelo.recomendar_historial(body.ids, top=10)
