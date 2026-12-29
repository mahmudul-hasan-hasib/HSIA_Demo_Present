# Graph Report - HSIAT  (2026-12-29)

## Corpus Check
- Corpus is ~21,445 words - fits in a single context window. You may not need a graph.

## Summary
- 417 nodes · 750 edges · 29 communities (16 shown, 13 thin omitted)
- Extraction: 93% EXTRACTED · 7% INFERRED · 0% AMBIGUOUS · INFERRED: 51 edges (avg confidence: 0.9)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- Detection and Tracking Pipeline
- FastAPI API and Data Models
- Figma Make Vite Plugins
- Frontend Dependencies and Tooling
- Frontend API Client
- SQLite Schema and Migration
- App UI and Formatting Helpers
- TypeScript Compiler Configuration
- Video Format Transcoding Tests
- Image and Text Search UI
- Video Data Hooks
- Bounding Box Overlay Canvas
- FastAPI Exception Handlers
- VigilAI Design Rationale
- View Error Boundary
- API Endpoint Documentation
- Project Agent Instructions
- Vite Dev Server Bootstrap
- Figma Make Integration Docs
- Person Numbering Migration

## God Nodes (most connected - your core abstractions)
1. `App()` - 35 edges
2. `detect_and_track()` - 24 edges
3. `compilerOptions` - 17 edges
4. `EmbeddingExtractor` - 16 edges
5. `run_pipeline()` - 16 edges
6. `_process_video_job_locked()` - 14 edges
7. `l2_normalize()` - 13 edges
8. `search_by_image()` - 12 edges
9. `transcode_to_browser_mp4()` - 12 edges
10. `VideoJob` - 11 edges

## Surprising Connections (you probably didn't know these)
- `Backend Python dependencies` --semantically_similar_to--> `VigilAI technology stack`  [INFERRED] [semantically similar]
  backend/requirements.txt → README.md
- `figma-make-app project instructions` --semantically_similar_to--> `Frontend figma-make-app instructions`  [INFERRED] [semantically similar]
  AGENTS.md → frontend/AGENTS.md
- `HTML #root mount for src/main.tsx` --conceptually_related_to--> `Vite development server on $PORT`  [INFERRED]
  frontend/index.html → AGENTS.md
- `global_people_ddl()` --uses--> `GlobalPerson`  [INFERRED]
  backend/migrate_db.py → backend/database.py
- `video_preview()` --uses--> `VideoConversionError`  [INFERRED]
  backend/main.py → backend/video_formats.py

## Import Cycles
- None detected.

## Communities (29 total, 13 thin omitted)

### Community 0 - "Detection and Tracking Pipeline"
Cohesion: 0.06
Nodes (24): search_by_image(), search_by_text(), _ActiveTrack, build_frame_boxes(), build_track_index(), cluster_segments(), _crop_from_bbox(), detect_and_track() (+16 more)

### Community 1 - "FastAPI API and Data Models"
Cohesion: 0.06
Nodes (48): Base, GlobalPerson, VideoJob, VisitSegment, BoxesOut, BoxOut, build_search_hits(), compute_kpis() (+40 more)

### Community 2 - "Figma Make Vite Plugins"
Cohesion: 0.05
Nodes (13): apiProxy(), figmaDependencyInstallReload(), figmaErrorOverlayReplay(), figmaLinkedPackageSourcemaps(), installedPath(), readSourceMap(), figmaMakeKitPlugin(), figmaMissedUpdateReload() (+5 more)

### Community 3 - "Frontend Dependencies and Tooling"
Cohesion: 0.06
Nodes (34): dependencies, react@^19.0.0, react-dom@^19.0.0, devDependencies, oxfmt@^0.76.0, tailwindcss@^4.0.0, @tailwindcss/vite@^4.0.0, @types/node@^22.0.0 (+26 more)

### Community 4 - "Frontend API Client"
Cohesion: 0.13
Nodes (21): API_BASE, Box, clearFrameBoxCache(), frameBoxCache, FrameBoxesPayload, getFrameBoxesCached(), Kpis, listVideos() (+13 more)

### Community 5 - "SQLite Schema and Migration"
Cohesion: 0.13
Nodes (7): init_db(), _set_sqlite_pragmas(), utcnow(), backup_database(), global_people_ddl(), migrate(), remap_index_files()

### Community 6 - "App UI and Formatting Helpers"
Cohesion: 0.15
Nodes (18): mediaUrl(), SearchHit, chips, clock(), dwell(), Icon(), models, pad() (+10 more)

### Community 7 - "TypeScript Compiler Configuration"
Cohesion: 0.11
Nodes (18): compilerOptions, allowImportingTsExtensions, baseUrl, isolatedModules, jsx, lib, module, moduleResolution (+10 more)

### Community 8 - "Video Format Transcoding Tests"
Cohesion: 0.22
Nodes (3): VideoFormatTests, transcode_to_browser_mp4(), VideoConversionError

### Community 9 - "Image and Text Search UI"
Cohesion: 0.20
Nodes (11): searchByImage(), App(), acceptReference(), jump(), localMatches(), searchFilters(), seek(), togglePlay() (+3 more)

### Community 10 - "Video Data Hooks"
Cohesion: 0.23
Nodes (9): getPeople(), getStatus(), getTracks(), VideoJob, normalizePeople(), PEOPLE_PARAMS, peopleCache, trackCache (+1 more)

### Community 11 - "Bounding Box Overlay Canvas"
Cohesion: 0.27
Nodes (8): TrackSeries, BoxOverlayCanvas(), DrawableBox, FrameCallbackVideo, lerpBox(), pad(), Props, short()

### Community 12 - "FastAPI Exception Handlers"
Cohesion: 0.33
Nodes (3): http_exception_handler(), unhandled_exception_handler(), validation_exception_handler()

### Community 13 - "VigilAI Design Rationale"
Cohesion: 0.25
Nodes (3): Backend Python dependencies, VigilAI technology stack, VigilAI

### Community 15 - "API Endpoint Documentation"
Cohesion: 0.40
Nodes (4): VigilAI REST API overview, GET /api/health, POST /api/videos/{video_id}/search/image and /search/text, POST /api/videos/upload

### Community 16 - "Project Agent Instructions"
Cohesion: 0.67
Nodes (3): figma-make-app project instructions, Frontend figma-make-app instructions, CLAUDE.md includes AGENTS.md

## Knowledge Gaps
- **8 isolated node(s):** `GET /api/health`, `POST /api/videos/{video_id}/search/image and /search/text`, `Per-video person numbering migration`, `figma-make-app project instructions`, `Backend Python dependencies` (+3 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 165 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **13 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `react` connect `Frontend Dependencies and Tooling` to `App UI and Formatting Helpers`, `Video Data Hooks`, `Bounding Box Overlay Canvas`?**
  _High betweenness centrality (0.073) - this node is a cross-community bridge._
- **Are the 9 inferred relationships involving `detect_and_track()` (e.g. with `.encode_reid()` and `BestShotSelector`) actually correct?**
  _`detect_and_track()` has 9 INFERRED edges - model-reasoned connections that need verification._
- **What connects `GET /api/health`, `POST /api/videos/{video_id}/search/image and /search/text`, `Per-video person numbering migration` to the rest of the system?**
  _8 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Detection and Tracking Pipeline` be split into smaller, more focused modules?**
  _Cohesion score 0.05760905760905761 - nodes in this community are weakly interconnected._
- **Why does `App()` connect `Image and Text Search UI` to `Frontend Dependencies and Tooling`, `Frontend API Client`, `App UI and Formatting Helpers`, `Video Data Hooks`, `Bounding Box Overlay Canvas`, `View Error Boundary`?**
  _High betweenness centrality (0.024) - this node is a cross-community bridge._
- **Are the 2 inferred relationships involving `EmbeddingExtractor` (e.g. with `search_by_image()` and `search_by_text()`) actually correct?**
  _`EmbeddingExtractor` has 2 INFERRED edges - model-reasoned connections that need verification._
- **Should `FastAPI API and Data Models` be split into smaller, more focused modules?**
  _Cohesion score 0.0639386189258312 - nodes in this community are weakly interconnected._