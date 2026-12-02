"""
Script para precalcular y guardar el campo `vector_embedding` de las canciones
en MongoDB Atlas usando el modelo local definido en services/embedding.py.

Uso (desde ml-backend/):
    python generar_embeddings.py           # procesa solo canciones sin embedding
    python generar_embeddings.py --force   # recalcula todas las canciones
"""

import asyncio
import sys

from services.embedding import (
    MODELO_EMBEDDING,
    construir_texto_cancion,
    generar_embeddings_lote,
)
from services.mongo import client, coleccion_canciones

TAMANO_LOTE = 10  # lotes pequeños para no superar el rate limit

import time

async def main(forzar: bool = False):
    filtro = {} if forzar else {
        "$or": [
            {"vector_embedding": None},
            {"vector_embedding": {"$exists": False}},
            {"vector_embedding": []},
        ]
    }

    pendientes = await coleccion_canciones.find(filtro).to_list(length=None)
    total = len(pendientes)

    print(f"Modelo: {MODELO_EMBEDDING}")
    print(f"Canciones a procesar: {total}")

    if total == 0:
        print("Todas las canciones ya tienen vector_embedding.")
        client.close()
        return

    actualizadas = 0
    dimension = 0

    for inicio in range(0, total, TAMANO_LOTE):
        lote = pendientes[inicio : inicio + TAMANO_LOTE]
        textos = [construir_texto_cancion(doc) for doc in lote]
        vectores = generar_embeddings_lote(textos)

        if vectores and dimension == 0:
            dimension = len(vectores[0])

        for doc, vec in zip(lote, vectores):
            await coleccion_canciones.update_one(
                {"_id": doc["_id"]},
                {"$set": {"vector_embedding": vec}},
            )
            actualizadas += 1

        print(f"  Progreso: {actualizadas}/{total} canciones actualizadas")
        # Pausa entre lotes para no superar el rate limit del plan gratuito
        if inicio + TAMANO_LOTE < total:
            print(f"  Esperando 15s para evitar rate limit...")
            time.sleep(15)

    print("\n" + "=" * 50)
    print(f"Embeddings guardados: {actualizadas}")
    print(f"Dimension del vector: {dimension}")
    client.close()


if __name__ == "__main__":
    forzar_flag = "--force" in sys.argv
    asyncio.run(main(forzar=forzar_flag))
