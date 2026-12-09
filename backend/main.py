import asyncio
import struct
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

import models
from database import engine, get_db
from transcriber import transcribe_pcm_chunk

models.Base.metadata.create_all(bind=engine)

app = FastAPI(title="Procucev Multilingual STT Service")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

FRONTEND_INDEX = Path(__file__).resolve().parent.parent / "frontend" / "index.html"

class TranscriptionCreate(BaseModel):
    title: Optional[str] = "Live Voice Note"
    transcript_text: str
    detected_languages: Optional[str] = "hi/en"
    duration_seconds: Optional[float] = 0.0

class TranscriptionUpdate(BaseModel):
    title: Optional[str] = None
    transcript_text: Optional[str] = None
    detected_languages: Optional[str] = None

@app.get("/")
def serve_ui():
    return FileResponse(FRONTEND_INDEX)

@app.websocket("/ws/transcribe")
async def websocket_transcribe(websocket: WebSocket):
    await websocket.accept()
    loop = asyncio.get_running_loop()
    speech_buffer = bytearray()
    has_speech = False
    silent_frames = 0
    lang_mode = websocket.query_params.get("lang", "hi-IN")

    BYTES_PER_SEC = 16000 * 2  # 32,000 bytes/sec
    MAX_BUFFER = BYTES_PER_SEC * 8

    try:
        while True:
            msg = await websocket.receive()

            if "text" in msg and msg["text"]:
                text_msg = msg["text"]
                if text_msg.startswith("LANG:"):
                    lang_mode = text_msg.split(":", 1)[1]
                elif text_msg == "FLUSH":
                    if len(speech_buffer) >= 4800:
                        chunk = bytes(speech_buffer)
                        speech_buffer.clear()
                        has_speech = False
                        silent_frames = 0
                        result = await loop.run_in_executor(None, transcribe_pcm_chunk, chunk, lang_mode)
                        if result["text"]:
                            await websocket.send_json({"type": "final", **result})
                    await websocket.send_json({"type": "flushed"})
                continue

            data = msg.get("bytes")
            if not data:
                continue

            samples = len(data) // 2
            if samples == 0:
                continue

            vals = struct.unpack(f"<{samples}h", data)
            rms = (sum(v * v for v in vals) / samples) ** 0.5 / 32768.0

            if rms >= 0.002:
                has_speech = True
                silent_frames = 0
                speech_buffer.extend(data)
            elif has_speech:
                silent_frames += 1
                speech_buffer.extend(data)

            # Flush when speaker pauses (~0.4s) or hits 8s
            if has_speech and (silent_frames >= 3 or len(speech_buffer) >= MAX_BUFFER):
                chunk = bytes(speech_buffer)
                speech_buffer.clear()
                has_speech = False
                silent_frames = 0
                result = await loop.run_in_executor(None, transcribe_pcm_chunk, chunk, lang_mode)
                if result["text"]:
                    await websocket.send_json({"type": "final", **result})

    except WebSocketDisconnect:
        pass

@app.post("/api/transcriptions", status_code=201)
def create_transcription(payload: TranscriptionCreate, db: Session = Depends(get_db)):
    base_title = (payload.title or "Voice Note").strip()
    existing = db.query(models.Transcription).filter(models.Transcription.title == base_title).first()
    if existing:
        count = db.query(models.Transcription).filter(models.Transcription.title.ilike(f"{base_title}%")).count()
        payload.title = f"{base_title} ({count + 1})"

    record = models.Transcription(**payload.model_dump())
    db.add(record)
    db.commit()
    db.refresh(record)
    return record

@app.get("/api/transcriptions")
def list_transcriptions(search: Optional[str] = None, db: Session = Depends(get_db)):
    query = db.query(models.Transcription).order_by(models.Transcription.created_at.desc())
    if search:
        query = query.filter(models.Transcription.transcript_text.ilike(f"%{search}%"))
    return query.all()

@app.get("/api/transcriptions/{item_id}")
def get_transcription(item_id: int, db: Session = Depends(get_db)):
    record = db.query(models.Transcription).filter(models.Transcription.id == item_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Transcription not found")
    return record

@app.put("/api/transcriptions/{item_id}")
def update_transcription(item_id: int, payload: TranscriptionUpdate, db: Session = Depends(get_db)):
    record = db.query(models.Transcription).filter(models.Transcription.id == item_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Transcription not found")
    for k, v in payload.model_dump(exclude_unset=True).items():
        setattr(record, k, v)
    db.commit()
    db.refresh(record)
    return record

@app.delete("/api/transcriptions/{item_id}", status_code=204)
def delete_transcription(item_id: int, db: Session = Depends(get_db)):
    record = db.query(models.Transcription).filter(models.Transcription.id == item_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Transcription not found")
    db.delete(record)
    db.commit()