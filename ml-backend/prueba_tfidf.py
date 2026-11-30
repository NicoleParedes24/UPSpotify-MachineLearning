"""
Prueba del modelo TF-IDF SIN MongoDB: usa los JSON de la carpeta Canciones/.
Ejecutar desde ml-backend:   python prueba_tfidf.py
"""
import json
import time
from pathlib import Path

from services.tfidf import ModeloTFIDF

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
    modelo = ModeloTFIDF()

    t = time.time()
    modelo.construir(canciones)
    print(f"Canciones: {len(canciones)} | Vocabulario: {len(modelo.vocabulario)} palabras"
          f" | Matriz: {modelo.matriz.shape} | {time.time() - t:.2f}s")

    # /search
    mostrar('buscar("amor corazon")', modelo.buscar("amor corazon"))
    mostrar('buscar("bad bunny")', modelo.buscar("bad bunny"))
    mostrar('buscar("salsa bailar")', modelo.buscar("salsa bailar"))
    mostrar('buscar("xyzabc") palabra inexistente', modelo.buscar("xyzabc"))

    # /recommend
    base = canciones[0]
    top10 = [r["id"] for r in modelo.buscar(base["titulo"])]
    mostrar(f'recomendar("{base["titulo"]}")', modelo.recomendar(base["id"]))
    mostrar(f'recomendar("{base["titulo"]}") excluyendo su Top 10',
            modelo.recomendar(base["id"], excluir=top10))

    # /recommend/history
    historial = [canciones[i]["id"] for i in (0, 1, 2)]
    print("\nHistorial:", [canciones[i]["titulo"] for i in (0, 1, 2)])
    mostrar("recomendar_historial", modelo.recomendar_historial(historial, top=5))
