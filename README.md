# VigilAI

VigilAI is a local CCTV video analytics application for reviewing uploaded footage. It detects and tracks people, groups appearances into visits, summarizes dwell time, and supports text- and image-based search within an indexed video.

## Features

- Upload FFmpeg-readable video formats, including MP4, MKV, AVI, MOV, and WebM, and monitor processing status.
- Review detected people, visits, bounding boxes, and dwell-time summaries.
- Search an indexed video using a reference image or a text description.
- Watch browser-compatible video with live detection overlays while indexing, then browse person crops in the web interface.

Search and re-identification results are similarity matches within a processed video; they are not verified real-world identities.

## Technology

| Area | Technologies |
| --- | --- |
| Frontend | React 19, TypeScript, Vite 8, Tailwind CSS 4 |
| API | Python, FastAPI, Pydantic, Uvicorn |
| Persistence | SQLAlchemy and SQLite |
| Video and vision | OpenCV, PyTorch, Ultralytics YOLO, BoT-SORT tracking, OSNet re-identification |
| Embeddings and search | OpenCLIP and FAISS |

FFmpeg with the `libx264` and AAC encoders must be installed and available on `PATH`. Uploaded videos are normalized to H.264/AAC MP4 for browser playback and analysis. Set `FFMPEG_BIN` if FFmpeg is installed at a non-default path.

The backend creates its local database and storage directories under `storage/`. Uploaded videos, generated crops, indexes, model files, and database files are runtime data and should not be committed to source control.

## Run locally on Windows

### Backend

Run Uvicorn as a single, non-reloading worker while video inference is active. In PowerShell:

```powershell
cd E:\HSIAT\backend
..\HSIAT\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000 --workers 1
```

This avoids reload-triggered request drops and serializes heavy inference in one process. If the bundled `HSIAT` environment is unavailable, create a supported environment from `backend` and use its Python executable for the same Uvicorn command:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000 --workers 1
```

The API listens on `http://127.0.0.1:8000`; check `/api/health` and `/docs` for backend status and interactive API documentation. GPU use depends on a compatible PyTorch/CUDA installation; processing can also run on CPU.

For a database created before per-video person numbering was added, stop Uvicorn and run the migration once from `backend`:

```powershell
..\HSIAT\Scripts\python.exe migrate_db.py
```

The migration writes a backup under `storage/backups/`. Fresh databases use the current schema automatically.

### Frontend

In a separate PowerShell terminal:

```powershell
cd E:\HSIAT\frontend
npm install
npm run dev -- --host 127.0.0.1
```

Open `http://127.0.0.1:8443/`. API and media requests use the Vite proxy to reach `http://127.0.0.1:8000`; proxy timeouts are five minutes and upstream failures return JSON. To target a different backend, set `VIGIL_API_TARGET` before starting Vite. `VITE_API_BASE` can optionally override the same-origin proxy with a direct API URL.

Every uploaded job is listed separately in Projects, including uploads that share a name and file size.

## API overview

- `GET /api/health` — service and device status.
- `GET /api/videos` and `POST /api/videos/upload` — list and upload video jobs.
- `GET /api/videos/{video_id}/status` — processing status.
- `GET /api/videos/{video_id}/people`, `/tracks`, and `/frames/{frame_idx}/boxes` — indexed results.
- `POST /api/videos/{video_id}/search/image` and `/search/text` — search within an indexed video.
- `GET /media/...` — locally stored uploads and generated crops.

## Responsible use and data policy

This section is deployment guidance, not a legal policy or a claim of regulatory compliance.

- Use the system only with footage you are authorized to process. Provide appropriate notice and establish a lawful basis before collecting or analyzing footage.
- Treat video, person crops, appearance descriptions, embeddings, and visit records as sensitive personal data. Minimize collection, restrict access, secure backups, and define and enforce a retention and deletion schedule.
- Treat detections, similarity scores, and descriptions as fallible estimates. Require human review; do not use them as proof of identity or as the sole basis for consequential decisions.
- The current API has no authentication or role-based access controls and permits requests from any CORS origin. Keep it bound to localhost for development. Do not expose it to a network or the public internet without adding and testing appropriate authentication, authorization, transport security, and operational safeguards.
- Review the licenses and usage terms for model weights and third-party dependencies before deployment or redistribution.

No project license is specified in this repository. Check applicable laws, organizational requirements, dependency licenses, and model terms before using or distributing the project.
