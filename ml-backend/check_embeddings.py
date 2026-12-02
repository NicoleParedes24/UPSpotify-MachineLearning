import asyncio, os
from motor.motor_asyncio import AsyncIOMotorClient
from dotenv import load_dotenv
load_dotenv()

async def check():
    client = AsyncIOMotorClient(os.getenv('MONGO_URI'))
    db = client[os.getenv('MONGO_DB_NAME')]
    total = await db['canciones'].count_documents({})
    # Buscar una cancion y ver si tiene vector_embedding
    sample = await db['canciones'].find_one({})
    vec = sample.get('vector_embedding') if sample else None
    print(f'Total canciones: {total}')
    print(f'vector_embedding en sample: {type(vec).__name__} - longitud: {len(vec) if isinstance(vec, list) else "N/A"}')
    client.close()

asyncio.run(check())
