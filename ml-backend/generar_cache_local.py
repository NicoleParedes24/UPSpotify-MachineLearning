"""
Genera embeddings de todas las canciones y los guarda en cache local (.npz)
Sin necesidad de escribir en MongoDB.
"""
import asyncio, time
from services.embedding import (
    ModeloEmbeddings, construir_texto_cancion,
    generar_embeddings_lote, CACHE_LOCAL_PATH
)
from services.mongo import coleccion_canciones, client

LOTE = 10
PAUSA = 35  # segundos entre lotes para no pasar el rate limit

async def main():
    canciones = await coleccion_canciones.find({}, {"_id": 0}).to_list(None)
    print(f"Canciones a procesar: {len(canciones)}")

    modelo = ModeloEmbeddings()
    claves = [modelo._clave_cancion(c) for c in canciones]
    cache  = modelo._cargar_cache_disco()

    pendientes_idx = [i for i, k in enumerate(claves) if k not in cache]
    print(f"Faltan en cache: {len(pendientes_idx)}")

    if not pendientes_idx:
        print("Cache ya completo.")
        client.close()
        return

    for i, inicio in enumerate(range(0, len(pendientes_idx), LOTE)):
        idx_lote = pendientes_idx[inicio: inicio + LOTE]
        textos   = [construir_texto_cancion(canciones[i]) for i in idx_lote]
        print(f"Lote {i+1}: canciones {inicio+1}-{min(inicio+LOTE, len(pendientes_idx))}")

        try:
            vectores = generar_embeddings_lote(textos)
            for idx, vec in zip(idx_lote, vectores):
                import numpy as np
                cache[claves[idx]] = np.asarray(vec)
            print(f"  OK — {len(idx_lote)} embeddings generados")
        except Exception as e:
            print(f"  ERROR: {e}")
            print(f"  Esperando 60s y reintentando...")
            time.sleep(60)
            continue

        # Guardar cache parcial por si se interrumpe
        import numpy as np
        claves_cache = list(cache.keys())
        matriz = np.vstack(list(cache.values()))
        modelo._guardar_cache_disco(claves_cache, matriz)
        print(f"  Cache guardado: {len(cache)} canciones")

        if inicio + LOTE < len(pendientes_idx):
            print(f"  Esperando {PAUSA}s...")
            time.sleep(PAUSA)

    print(f"\nListo. Cache en: {CACHE_LOCAL_PATH}")
    client.close()

asyncio.run(main())
