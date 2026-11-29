"""
Script para agregar SOLO canciones nuevas sin borrar las existentes.
"""
import json
import os
import asyncio
from pathlib import Path
from bson import ObjectId
from motor.motor_asyncio import AsyncIOMotorClient
from dotenv import load_dotenv

load_dotenv()

ARCHIVO = Path(__file__).parent.parent / "Canciones" / "canciones_balada_salsa-v4.json"


async def main():
    client = AsyncIOMotorClient(os.getenv("MONGO_URI"))
    db = client[os.getenv("MONGO_DB_NAME")]
    coleccion = db["canciones"]

    count_antes = await coleccion.count_documents({})
    print(f"Canciones antes: {count_antes}")

    with open(ARCHIVO, "r", encoding="utf-8") as f:
        canciones = json.load(f)

    print(f"Canciones en archivo: {len(canciones)}\n")

    insertadas = 0
    duplicadas = 0

    for cancion in canciones:
        existe = await coleccion.find_one({
            "titulo": cancion["titulo"],
            "artista": cancion["artista"]
        })
        if existe:
            print(f"  [DUPLICADO] {cancion['titulo']} - {cancion['artista']}")
            duplicadas += 1
            continue

        oid = ObjectId()
        documento = {
            "_id":              oid,
            "id":               str(oid),
            "titulo":           cancion.get("titulo", ""),
            "artista":          cancion.get("artista", ""),
            "album":            cancion.get("album", ""),
            "genero":           cancion.get("genero", ""),
            "letra":            cancion.get("letra", ""),
            "fragmento":        cancion.get("fragmento", ""),
            "youtube_id":       cancion.get("youtube_id", ""),
            "vector_embedding": None,
        }
        await coleccion.insert_one(documento)
        print(f"  [OK] {cancion['titulo']} - {cancion['artista']}")
        insertadas += 1

    count_despues = await coleccion.count_documents({})
    print(f"\n{'='*50}")
    print(f"Insertadas:  {insertadas}")
    print(f"Duplicadas:  {duplicadas}")
    print(f"Total en BD: {count_despues}")
    client.close()


if __name__ == "__main__":
    asyncio.run(main())
