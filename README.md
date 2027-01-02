# Regnox

![Regnox logo](frontend/public/regnox-logo.png)

Regnox is a local CCTV video analytics application. Upload and review footage, inspect people and visits, search within videos, build persistent identity profiles, and discover possible matches across videos.

> Detection, appearance similarity, and cross-video results are estimates. Cross-video results are candidates for human review; the application does not verify real-world identity or automatically merge identities.

## Features

- Upload video files that the installed FFmpeg build can decode, including common formats such as MP4, MKV, AVI, MOV, and WebM.
- Convert uploads to browser-compatible H.264 MP4 and view a live processing preview with person-detection overlays.
- Browse people, visits, dwell-time summaries, and sampled tracks; jump from a person or result to a point in the video.
- Search a processed video by text description or reference image, with visit and dwell-time filters.
- View single-video identity profiles using face, body, or hybrid evidence.
- Search identity candidates across completed videos, inspect appearance comparisons, and manually confirm or reject candidates.
- Monitor one, two, or four video feeds in the workspace.
- Switch between Day and Night themes; the selected theme is saved in the browser.

## Project layout

- `backend/` - FastAPI application, video processing, tracking, identity and cross-video search, database models, and migrations.
- `frontend/` - React, TypeScript, and Vite web application.
- `frontend/public/regnox-logo.png` - Regnox application logo and favicon source.
- `storage/` - Local database and runtime data. The backend creates this directory as needed.

## Technology

| Area | Technologies |
| --- | --- |
| Web app | React 19, TypeScript, Vite 8, Tailwind CSS 4 |
| API | Python, FastAPI, Pydantic, Uvicorn |
| Database | SQLAlchemy and SQLite |
| Video and tracking | FFmpeg, OpenCV, Ultralytics YOLO, BoxMOT/BoT-SORT |
| Search and identity | OpenCLIP, FAISS, face and body appearance embeddings |

## Requirements

- Python 3.10 or later.
- Node.js and npm.
- FFmpeg available on `PATH`, with the `libx264` video encoder and AAC audio encoder.
- For GPU inference, a compatible PyTorch/CUDA installation. CPU inference is also supported.

The default detector is `yolo26m.pt`. The available choices are `yolo26n.pt`, `yolo26s.pt`, and `yolo26m.pt`. The default upload confidence threshold is `0.45`; the default Re-ID threshold is `0.75`.

## Run locally on Windows

Open separate PowerShell terminals for the backend and frontend. Replace `E:\HSIAT` below if the repository is in a different location.

### Backend

The repository's bundled Python environment can be used from the backend directory:

```powershell
cd E:\HSIAT\backend
..\HSIAT\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000 --workers 1
```

If that environment is unavailable, create a virtual environment and install the backend requirements:

```powershell
cd E:\HSIAT\backend
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000 --workers 1
```

Keep Uvicorn to one worker while processing video. The backend uses in-process locks for model inference and job coordination. A server restart interrupts jobs that are queued or processing; those video jobs are marked failed and can be reprocessed from the UI. Running cross-video searches are marked interrupted and must be started again.

The API is available at `http://127.0.0.1:8000`. Check `http://127.0.0.1:8000/api/health` for service/device status and `http://127.0.0.1:8000/docs` for interactive API documentation.

### Frontend

```powershell
cd E:\HSIAT\frontend
npm install
npm run dev -- --host 127.0.0.1
```

Open `http://127.0.0.1:8443/`. The Vite server proxies `/api` and `/media` requests to the backend at `http://127.0.0.1:8000` by default. To verify a production build, run:

```powershell
npm run build
```

## Configuration

| Variable | Used by | Default | Purpose |
| --- | --- | --- | --- |
| `FFMPEG_BIN` | Backend | `ffmpeg` | FFmpeg executable name or path. |
| `FACE_DETECTOR` | Backend | `SCRFD` | Face detector selection: `SCRFD`, `YUNET`, or `RETINAFACE`. |
| `FACE_DETECTOR_FALLBACK` | Backend | `YUNET` | Fallback face detector. |
| `VIGIL_API_TARGET` | Vite | `http://127.0.0.1:8000` | Backend target for the `/api` and `/media` development proxies. This existing variable name is retained for compatibility. |
| `VITE_API_BASE` | Frontend | Empty | Set a direct API base URL to bypass the Vite proxy; normally leave it unset during local development. |
| `PORT` | Vite | `8443` | Frontend development and preview server port. |

The Vite proxy allows up to five minutes for requests. It returns HTTP 502 when the backend cannot be reached.

## Defaults and matching thresholds

- Uploads default to `yolo26m.pt`, confidence `0.45`, and Re-ID threshold `0.75`. The API accepts confidence values from `0.05` to `1.0` and Re-ID thresholds from `0.1` to `1.0`.
- The Cross-Video Search UI starts with `top_k=10`, `min_confidence=0.70`, and excludes the source video. The API defaults are `top_k=50`, `min_confidence=0.0`, and source-video exclusion enabled when those fields are omitted.
- Server-side cross-video decision defaults are configured in `backend/config.py`: face match/strong/conflict thresholds are `0.50`/`0.62`/`0.34`; body match/support/ambiguous-low thresholds are `0.90`/`0.78`/`0.84`.

These are matching and filtering thresholds, not probabilities that a candidate is a verified person.

## API overview

The full schemas and parameter details are available from `/docs`.

### Video processing

- `GET /api/health` - API and device status.
- `GET /api/videos` - List video jobs.
- `POST /api/videos/upload` - Upload and queue a video.
- `GET /api/videos/{video_id}/status` - Processing status and summary.
- `GET /api/videos/{video_id}/preview` - Browser-compatible MP4 preview.
- `POST /api/videos/{video_id}/reprocess` - Reprocess an existing upload.
- `GET /api/videos/{video_id}/people` - People, visits, and dwell-time data.
- `GET /api/videos/{video_id}/tracks` - Sampled tracks.
- `GET /api/videos/{video_id}/frames/{frame_idx}/boxes` - Detection boxes for a frame.
- `POST /api/videos/{video_id}/search/image` and `POST /api/videos/{video_id}/search/text` - Search within one video.

### Identity profiles

- `POST /api/videos/{video_id}/identities/build` - Build or rebuild profiles.
- `GET /api/videos/{video_id}/identities` - List profiles.
- `GET /api/videos/{video_id}/identities/{identity_id}` - Profile details.
- `GET /api/videos/{video_id}/identities/{identity_id}/tracks` and `/appearances` - Profile tracks and appearances.

### Cross-video search

- `GET /api/cross-video/targets` - List searchable profiles.
- `GET /api/cross-video/index/status` and `POST /api/cross-video/index/rebuild` - Inspect or rebuild the cross-video index.
- `POST /api/cross-video/search` - Start a search; returns HTTP 202 with a search ID.
- `GET /api/cross-video/search/{search_id}` and `GET /api/cross-video/search/{search_id}/results` - Check progress and retrieve candidates.
- `POST /api/cross-video/search/{search_id}/cancel` - Request cancellation.
- `GET /api/cross-video/candidates/{candidate_id}` - Retrieve candidate and appearance details.
- `GET /api/cross-video/identities/{identity_id}/candidates` - List candidates associated with a profile.
- `POST /api/cross-video/candidates/{candidate_id}/review` - Mark a candidate confirmed, rejected, or unreviewed.

Generated media is served from `/media/`.

## Database and runtime data

The backend stores its SQLite database, uploaded and normalized videos, generated crops, indexes, and model files under `storage/`. Keep this directory backed up separately from source code; it may contain sensitive footage and derived data.

The application creates tables for a new database and adds missing cross-video tables at startup. If upgrading a database from before identity profiles and per-video person numbering were introduced, stop the backend and run the full migration once from `backend/`:

```powershell
..\HSIAT\Scripts\python.exe migrate_db.py
```

Use the virtual-environment Python instead if you installed dependencies there. The migration writes a backup under `storage/backups/`. Keep a separate backup of `storage/` before upgrading an existing database.

## Responsible use and security

This guidance is not legal advice or a claim of regulatory compliance.

- Process only footage you are authorized to use, and provide any required notice.
- Treat video, crops, appearance descriptions, embeddings, and visit records as sensitive personal data. Restrict access and define retention and deletion procedures.
- Review detections and similarity candidates manually. Do not treat them as proof of identity or use them as the sole basis for consequential decisions.
- The API has no authentication or role-based access controls and permits requests from any CORS origin. Keep the development backend bound to localhost. Do not expose it to a network or the public internet without adding and testing appropriate security controls.
- Review dependency and model-weight licenses and usage terms before deployment or redistribution.

No project license is specified in this repository. Check applicable laws, organizational requirements, dependency licenses, and model terms before using or distributing Regnox.
