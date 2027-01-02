# VigilAI

VigilAI is a local CCTV video analytics application for reviewing uploaded footage. It detects and tracks people, groups appearances into visits, summarizes dwell time, and supports text- and image-based search within an indexed video.

## Features

- Upload FFmpeg-readable video formats, including MP4, MKV, AVI, MOV, and WebM, and monitor processing status.
- Review detected people, visits, bounding boxes, and dwell-time summaries.
- Search an indexed video using a reference image or a text description.
- Watch browser-compatible video with live detection overlays while indexing, then browse person crops in the web interface.

Search and re-identification results are similarity matches within a processed video; they are not verified real-world identities.

## Project structure

- `backend/` - FastAPI API, video pipeline, tracking, embeddings, search, and SQLite models.
- `frontend/` - React + Vite + Tailwind CSS web interface.
- `storage/` - local runtime data (uploads, crops, indexes, DB, models); created at runtime and ignored by git.
- `graphify-out/` - generated knowledge-graph artifacts (not application runtime data).

## Technology

| Area | Technologies |
| --- | --- |
| Frontend | React 19, TypeScript, Vite 8, Tailwind CSS 4 |
| API | Python, FastAPI, Pydantic, Uvicorn |
| Persistence | SQLAlchemy and SQLite |
| Video and vision | OpenCV, PyTorch, Ultralytics YOLO, BoT-SORT tracking, OSNet re-identification |
| Embeddings and search | OpenCLIP and FAISS |

## Prerequisites

- Python 3.10+ (for the backend)
- Node.js + npm (for the frontend)
- FFmpeg with `libx264` and AAC encoders available on `PATH` (set `FFMPEG_BIN` to override)

The backend creates its local database and storage directories under `storage/`. Uploaded videos, generated crops, indexes, model files, and database files are runtime data and should not be committed to source control.

## Run locally (Windows / PowerShell)

### Backend

Run Uvicorn as a single, non-reloading worker while video inference is active (inference is serialized and reloads can drop requests).

```powershell
cd E:\HSIAT\backend
..\HSIAT\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000 --workers 1
```

If the bundled `HSIAT` environment is unavailable, create one from `backend/requirements.txt`:

```powershell
cd E:\HSIAT\backend
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000 --workers 1
```

The API listens on `http://127.0.0.1:8000` (`/api/health` for status, `/docs` for interactive API docs). GPU use depends on a compatible PyTorch/CUDA install; CPU also works.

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

Open `http://127.0.0.1:8443/`. The dev server proxies `/api` and `/media` to `http://127.0.0.1:8000` (5 min timeout, JSON errors on upstream failure).

- `VIGIL_API_TARGET` - change the backend the Vite proxy targets.
- `VITE_API_BASE` - optional direct API base URL (bypasses the same-origin proxy).

Every uploaded job is listed separately in Projects, including uploads that share a name and file size.

## API overview

- `GET /api/health` - service and device status.
- `GET /api/videos`, `POST /api/videos/upload` - list and upload video jobs.
- `GET /api/videos/{video_id}/status`, `/preview` - processing status and browser-preview video.
- `POST /api/videos/{video_id}/reprocess` - re-run processing for a job.
- `GET /api/videos/{video_id}/people`, `/tracks`, `/frames/{frame_idx}/boxes` - indexed results.
- `POST /api/videos/{video_id}/search/image`, `/search/text` - search within an indexed video.
- `POST /api/videos/{video_id}/identities/build`, `GET /api/videos/{video_id}/identities...` - identity profiles/appearances for a video.
- `GET/POST /api/cross-video/...` - cross-video search targets, index, searches, and candidate review.
- `GET /media/...` - locally stored uploads and generated crops.

See `http://127.0.0.1:8000/docs` for the full request/response schema.

## Responsible use and data policy

This section is deployment guidance, not a legal policy or a claim of regulatory compliance.

- Use the system only with footage you are authorized to process. Provide appropriate notice and establish a lawful basis before collecting or analyzing footage.
- Treat video, person crops, appearance descriptions, embeddings, and visit records as sensitive personal data. Minimize collection, restrict access, secure backups, and define and enforce a retention and deletion schedule.
- Treat detections, similarity scores, and descriptions as fallible estimates. Require human review; do not use them as proof of identity or as the sole basis for consequential decisions.
- The current API has no authentication or role-based access controls and permits requests from any CORS origin. Keep it bound to localhost for development. Do not expose it to a network or the public internet without adding and testing appropriate authentication, authorization, transport security, and operational safeguards.
- Review the licenses and usage terms for model weights and third-party dependencies before deployment or redistribution.

No project license is specified in this repository. Check applicable laws, organizational requirements, dependency licenses, and model terms before using or distributing the project.
