"""
Prueba del modelo de Embeddings IA SIN MongoDB: usa los JSON de la carpeta Canciones/.
Ejecutar desde ml-backend:   python prueba_embedding.py
"""
import json
import time
from pathlib import Path

from services.embedding import ModeloEmbeddings

CANCIONES_DIR = Path(__file__).parent.parent / "Canciones"


def cargar_canciones() -> list[dict]:
    canciones = []
    for archivo in sorted(CANCIONES_DIR.glob("*.json")):
        with open(archivo, encoding="utf-8") as f:
            for c in json.load(f):
                c["id"] = f"local{len(canciones)}"   # id falso (en Mongo sera el ObjectId)
                canciones.append(c)
    return canciones


def mostrar(titulo, resultados):
    print(f"\n=== {titulo} ===")
    for r in resultados:
        print(f"  {r['similitud']:.3f}  {r['titulo']} - {r['artista']} [{r['genero']}]")
    if not resultados:
        print("  (sin resultados)")


if __name__ == "__main__":
    canciones = cargar_canciones()
    modelo_ai = ModeloEmbeddings()

    t = time.time()
    modelo_ai.construir(canciones)
    print(
        f"Canciones: {len(canciones)} | Matriz: {modelo_ai.matriz.shape} "
        f"| {time.time() - t:.2f}s"
    )

    # /search/ai
    mostrar('buscar("amor corazon")', modelo_ai.buscar("amor corazon"))
    mostrar('buscar("cancion triste de desamor")', modelo_ai.buscar("cancion triste de desamor"))
    mostrar('buscar("bad bunny")', modelo_ai.buscar("bad bunny"))
    mostrar('buscar("salsa bailar")', modelo_ai.buscar("salsa bailar"))

    # /recommend/ai
    base = canciones[0]
    top10 = [r["id"] for r in modelo_ai.buscar(base["titulo"])]
    mostrar(f'recomendar("{base["titulo"]}")', modelo_ai.recomendar(base["id"]))
    mostrar(
        f'recomendar("{base["titulo"]}") excluyendo su Top 10',
        modelo_ai.recomendar(base["id"], excluir=top10),
    )

    # /recommend/history/ai
    historial = [canciones[i]["id"] for i in (0, 1, 2)]
    print("\nHistorial:", [canciones[i]["titulo"] for i in (0, 1, 2)])
    mostrar("recomendar_historial", modelo_ai.recomendar_historial(historial, top=5))
