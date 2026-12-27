# VigilAI

VigilAI is a local CCTV video analytics application for reviewing uploaded footage. It detects and tracks people, groups appearances into visits, summarizes dwell time, and supports text- and image-based search within an indexed video.

## Features

- Upload MP4, MKV, or AVI footage and monitor processing status.
- Review detected people, visits, bounding boxes, and dwell-time summaries.
- Search an indexed video using a reference image or a text description.
- Browse annotated video and person crops in the web interface.

Search and re-identification results are similarity matches within a processed video; they are not verified real-world identities.

## Technology

| Area | Technologies |
| --- | --- |
| Frontend | React 19, TypeScript, Vite 8, Tailwind CSS 4 |
| API | Python, FastAPI, Pydantic, Uvicorn |
| Persistence | SQLAlchemy and SQLite |
| Video and vision | OpenCV, PyTorch, Ultralytics YOLO, BoT-SORT tracking, OSNet re-identification |
| Embeddings and search | OpenCLIP and FAISS |

The backend creates its local database and storage directories under `storage/`. Uploaded videos, generated crops, indexes, model files, and database files are runtime data and should not be committed to source control.

## Run locally on Windows

### Backend

Use a Python version supported by the packages in `backend/requirements.txt`. In PowerShell:

```powershell
cd E:\HSIAT\backend
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

The API listens on `http://127.0.0.1:8000`. Check `http://127.0.0.1:8000/api/health` for backend status and `http://127.0.0.1:8000/docs` for interactive API documentation. GPU use depends on a compatible PyTorch/CUDA installation; processing can also run on CPU.

### Frontend

In a separate PowerShell terminal:

```powershell
cd E:\HSIAT\frontend
npm install
npm run dev
```

Open the URL printed by Vite. The frontend defaults to the API at `http://localhost:8000`. To use another API URL, set `VITE_API_BASE` in a local frontend environment file, for example:

```dotenv
VITE_API_BASE=http://127.0.0.1:8000
```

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
