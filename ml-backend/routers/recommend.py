import asyncio
from typing import List

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from models.cancion import CancionResumen
from services.embedding import modelo_ai

router = APIRouter(tags=["Embeddings IA"])


class BusquedaAIRequest(BaseModel):
    query: str


class RecomendarAIRequest(BaseModel):
    id: str
    excluir: List[str] = []


class HistorialAIRequest(BaseModel):
    ids: List[str]


# Top 10 canciones usando embeddings de Gemini
@router.post("/search/ai", response_model=List[CancionResumen])
async def search_ai(body: BusquedaAIRequest):
    if not body.query.strip():
        raise HTTPException(status_code=400, detail="La busqueda esta vacia")
    try:
        return await asyncio.to_thread(modelo_ai.buscar, body.query, 10)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Error al consultar Gemini Embeddings: {exc}")


# 3 canciones mas similares usando embeddings
@router.post("/recommend/ai", response_model=List[CancionResumen])
async def recommend_ai(body: RecomendarAIRequest):
    try:
        return modelo_ai.recomendar(body.id, body.excluir, top=3)
    except KeyError:
        raise HTTPException(status_code=404, detail="Cancion no encontrada")


# Sugerencias personalizadas segun el historial usando embeddings
@router.post("/recommend/history/ai", response_model=List[CancionResumen])
async def recommend_history_ai(body: HistorialAIRequest):
    return modelo_ai.recomendar_historial(body.ids, top=10)
