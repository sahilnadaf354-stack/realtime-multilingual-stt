# Procucev Multilingual Real-Time Speech-to-Text Service

A full-stack, real-time multilingual (**Hindi + English**) speech-to-text web application powered by a self-hosted **Faster-Whisper** engine, **FastAPI** WebSockets, and **PostgreSQL** persistence.

## Architecture & Tech Stack
- **Backend:** Python 3.11, FastAPI, Uvicorn, WebSockets (`/ws/transcribe`)
- **Speech Engine:** Self-hosted `faster-whisper` (`small` int8 quantized model) with silence-based utterance segmentation, automatic gain normalization, and anti-hallucination filtering
- **Database:** PostgreSQL (Neon) via SQLAlchemy ORM (`GET`, `POST`, `PUT`, `DELETE` CRUD + search)
- **Frontend:** Responsive Studio UI (HTML5, Tailwind CSS, Web Audio API 16kHz PCM resampler, live frequency visualizer, and low-latency interim preview)

## API Endpoints
- `GET /` — Serves the real-time transcription studio UI
- `WS /ws/transcribe` — Streams 16kHz mono PCM audio and returns transcribed utterances
- `POST /api/transcriptions` — Saves a completed transcription to PostgreSQL
- `GET /api/transcriptions?search=` — Lists and filters saved transcriptions
- `PUT /api/transcriptions/{id}` — Updates an existing transcription
- `DELETE /api/transcriptions/{id}` — Deletes a transcription

## Local Setup
1. Clone the repository and create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # Windows: .\venv\Scripts\Activate.ps1
   pip install -r backend/requirements.txt