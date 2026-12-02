# UPSpotify — Backend

FastAPI backend for **UPSpotify**, an intelligent music search and recommendation system built as a Machine Learning course project at Universidad Politécnica Salesiana.

## Features

- **Classic search** — TF-IDF with BM25 scoring and cosine similarity
- **AI search** — Gemini LLM embeddings for semantic understanding
- **Recommendations** — 3 similar songs per result using cosine similarity
- **History-based recommendations** — personalized suggestions from listening history
- **Popular songs** — endpoint for trending songs by popularity

## Tech Stack

- Python 3.11+
- FastAPI
- MongoDB Atlas (Motor async client)
- NumPy (TF-IDF matrix operations)
- Google Gemini API (embeddings)
- NLTK (stemming, stopwords)

## Project Structure

```
ml-backend/
  main.py               # FastAPI app entry point
  requirements.txt      # Dependencies
  routers/
    search.py           # /search, /search/ai endpoints
    recommend.py        # /recommend/ai, /recommend/history/ai endpoints
    songs.py            # /popular, /song/{id} endpoints
  services/
    tfidf.py            # TF-IDF + BM25 model
    embedding.py        # Gemini embeddings model
    mongo.py            # MongoDB connection
  models/
    cancion.py          # Pydantic schemas
```

## Getting Started

```bash
pip install -r requirements.txt
```

Create a `.env` file:

```env
MONGO_URI=mongodb+srv://user:password@cluster.mongodb.net/
MONGO_DB_NAME=upspotify
LLM_API_KEY=your_gemini_api_key
EMBEDDING_MODEL=gemini-embedding-001
```

Run the server:

```bash
uvicorn main:app --reload
```

API runs at `http://localhost:8000`. Interactive docs at `http://localhost:8000/docs`.

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/search` | Top 10 songs by TF-IDF + BM25 |
| POST | `/search/ai` | Top 10 songs by Gemini embeddings |
| POST | `/recommend` | 3 similar songs by TF-IDF |
| POST | `/recommend/ai` | 3 similar songs by Gemini embeddings |
| POST | `/recommend/history` | Personalized suggestions from history |
| POST | `/recommend/history/ai` | AI personalized suggestions from history |
| GET | `/popular` | 20 most popular songs |
| GET | `/song/{id}` | Full song details with lyrics |

## Deploy

Configured for Render — see `render.yaml`. Connect this repo to Render and set the environment variables in the dashboard.

## Frontend

Frontend repo: [1021-scastillo-upspotify-coseno-embedding-frontend](https://github.com/Santiago193/1021-scastillo-upspotify-coseno-embedding-frontend)
