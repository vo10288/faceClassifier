#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Face Classifier & Forensic Reporter
====================================
Scansiona ricorsivamente una directory contenente immagini e/o video,
rileva tutti i visi presenti usando ArcFace (via InsightFace),
li raggruppa per identità tramite clustering DBSCAN sugli embedding
e produce un report HTML standalone con due modalità:

  * Modalità NORMALE       -> immagini ad alta qualità per consultazione
  * Modalità FORENSIC      -> immagini compresse + hash SHA-256 + metadata

I visi vengono annotati con:
  * tag-angoli giallo acceso (solo i 4 spigoli del bounding box, non
    il classico rettangolo a linea continua)
  * 106 face landmark in giallo acceso

Per ogni viso il report mostra sia il fotogramma originale (immagine o
frame di video) sia la versione annotata, affiancate.

Esempio d'uso:
    python face_classifier.py /path/alle/evidenze -o /path/output

Dipendenze:
    pip install insightface onnxruntime opencv-python numpy scikit-learn Pillow

Autore: generato da Claude per uso forense / investigativo.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import html
import json
import os
import sys
import time
import warnings

# Sopprimi i warning rumorosi di insightface/onnxruntime/scikit-image che
# inquinano l'output ma non indicano problemi reali.
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="onnxruntime")
warnings.filterwarnings("ignore", category=UserWarning, module="insightface")
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from PIL import Image
from sklearn.cluster import DBSCAN

# InsightFace viene importato lazy dentro init_model() perché il caricamento
# del modello è lento e vogliamo evitare l'import in caso di --help.

# ---------------------------------------------------------------------------
# Costanti di configurazione
# ---------------------------------------------------------------------------

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg"}

# Giallo acceso in BGR (formato OpenCV)
YELLOW_BGR = (0, 255, 255)

# Parametri clustering: ArcFace produce embedding a 512 dim; con metrica
# cosine una soglia 0.45 è un buon compromesso tra precisione e recall.
DEFAULT_DBSCAN_EPS = 0.45
DEFAULT_MIN_SAMPLES = 1   # 1 = consideriamo anche i visi unici come cluster

# Qualità JPEG per i due profili di compressione
QUALITY_NORMAL = 88
QUALITY_FORENSIC = 55

# Estrazione frame: ne prendiamo uno ogni N per non esplodere su video lunghi
DEFAULT_VIDEO_FRAME_STEP = 30   # ~1 frame/secondo a 30fps


# ---------------------------------------------------------------------------
# Strutture dati
# ---------------------------------------------------------------------------

@dataclass
class FaceRecord:
    """Una singola detection di un viso."""
    source_path: str           # percorso file sorgente (assoluto)
    source_type: str           # "image" | "video"
    frame_index: int | None    # solo per video
    timestamp_sec: float | None  # solo per video
    bbox: list[float]          # [x1, y1, x2, y2]
    det_score: float           # confidence detection
    embedding: np.ndarray = field(repr=False)  # 512 dim
    landmarks: np.ndarray = field(repr=False)  # (106, 2) o (5, 2)
    # Riempiti dopo il rendering
    face_uid: int = -1           # ID progressivo univoco di scoperta (per GUI / preview)
    cluster_id: int = -1
    original_b64_normal: str = ""
    annotated_b64_normal: str = ""
    original_b64_forensic: str = ""
    annotated_b64_forensic: str = ""
    source_sha256: str = ""
    annotated_sha256: str = ""


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def init_model(det_size: int = 640, ctx_id: int = 0):
    """Inizializza FaceAnalysis di InsightFace (modello buffalo_l)."""
    print("[*] Caricamento modello ArcFace (buffalo_l)...", flush=True)
    from insightface.app import FaceAnalysis  # import lazy
    app = FaceAnalysis(name="buffalo_l",
                       allowed_modules=["detection", "landmark_2d_106", "recognition"])
    # ctx_id = 0 -> GPU 0 ; -1 -> CPU. Se la GPU non c'è cade in fallback.
    try:
        app.prepare(ctx_id=ctx_id, det_size=(det_size, det_size))
    except Exception:
        app.prepare(ctx_id=-1, det_size=(det_size, det_size))
    print("[+] Modello pronto.", flush=True)
    return app


def sha256_of_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def sha256_of_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def encode_jpeg_b64(img_bgr: np.ndarray, quality: int) -> tuple[str, bytes]:
    """Codifica un'immagine BGR in JPEG -> (base64_string, raw_bytes)."""
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Impossibile codificare JPEG")
    raw = buf.tobytes()
    return base64.b64encode(raw).decode("ascii"), raw


def iter_media_files(root: Path) -> Iterable[Path]:
    """Itera ricorsivamente tutti i file media supportati."""
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        if ext in IMAGE_EXTS or ext in VIDEO_EXTS:
            yield p


# ---------------------------------------------------------------------------
# Disegno annotazioni
# ---------------------------------------------------------------------------

def draw_corner_box(img: np.ndarray, bbox, color=YELLOW_BGR,
                    thickness: int = 2, corner_ratio: float = 0.22) -> None:
    """Disegna solo i 4 angoli del bounding box, non un rettangolo pieno.

    corner_ratio: lunghezza del braccio dell'angolo come frazione del lato
                  più corto del bbox (clamp a [8, 40] px).
    """
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    w = max(1, x2 - x1)
    h = max(1, y2 - y1)
    cl = int(round(min(w, h) * corner_ratio))
    cl = max(8, min(cl, 40))

    # top-left
    cv2.line(img, (x1, y1), (x1 + cl, y1), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y1), (x1, y1 + cl), color, thickness, cv2.LINE_AA)
    # top-right
    cv2.line(img, (x2, y1), (x2 - cl, y1), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y1), (x2, y1 + cl), color, thickness, cv2.LINE_AA)
    # bottom-left
    cv2.line(img, (x1, y2), (x1 + cl, y2), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y2), (x1, y2 - cl), color, thickness, cv2.LINE_AA)
    # bottom-right
    cv2.line(img, (x2, y2), (x2 - cl, y2), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y2), (x2, y2 - cl), color, thickness, cv2.LINE_AA)


def draw_landmarks(img: np.ndarray, landmarks: np.ndarray,
                   color=YELLOW_BGR, radius: int = 1) -> None:
    """Disegna ogni landmark come piccolo cerchio pieno."""
    for (x, y) in landmarks:
        cv2.circle(img, (int(round(x)), int(round(y))), radius, color, -1, cv2.LINE_AA)


def draw_label(img: np.ndarray, bbox, text: str,
               color=YELLOW_BGR, scale: float = 0.55, thickness: int = 1) -> None:
    """Etichetta testuale sopra il bbox (per ID viso)."""
    x1, y1, _, _ = [int(round(v)) for v in bbox]
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, thickness)
    y_text = max(th + 4, y1 - 6)
    # piccolo background scuro semi-trasparente per leggibilità
    overlay = img.copy()
    cv2.rectangle(overlay, (x1, y_text - th - 4), (x1 + tw + 6, y_text + baseline),
                  (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, dst=img)
    cv2.putText(img, text, (x1 + 3, y_text - 2),
                cv2.FONT_HERSHEY_DUPLEX, scale, color, thickness, cv2.LINE_AA)


def annotate_frame(frame_bgr: np.ndarray, faces, cluster_ids: list[int]) -> np.ndarray:
    """Restituisce una copia annotata del frame con tag-angoli + landmark.

    Supporta sia oggetti `Face` di InsightFace (attributi .landmark_2d_106 / .kps)
    sia le nostre `FaceRecord` (attributo .landmarks gi\u00e0 estratto).
    """
    out = frame_bgr.copy()
    for face, cid in zip(faces, cluster_ids):
        bbox = face.bbox
        # FaceRecord -> .landmarks ; Face di InsightFace -> .landmark_2d_106 o .kps
        lmk = getattr(face, "landmarks", None)
        if lmk is None:
            lmk = getattr(face, "landmark_2d_106", None)
        if lmk is None:
            lmk = getattr(face, "kps", None)
        if lmk is not None:
            draw_landmarks(out, lmk)
        draw_corner_box(out, bbox)
        label = f"ID {cid:03d}" if cid >= 0 else "ID ?"
        draw_label(out, bbox, label)
    return out


# ---------------------------------------------------------------------------
# Processing immagini e video
# ---------------------------------------------------------------------------

def process_image_file(app, path: Path, file_hash: str,
                       uid_counter: list[int],
                       live_dir: Path | None = None
                       ) -> tuple[np.ndarray, list[FaceRecord]]:
    """Ritorna (frame_originale, lista_face_record_senza_cluster)."""
    img = cv2.imread(str(path))
    if img is None:
        return None, []
    faces = app.get(img)
    records: list[FaceRecord] = []
    for f in faces:
        lmk = getattr(f, "landmark_2d_106", None)
        if lmk is None:
            lmk = f.kps
        rec = FaceRecord(
            source_path=str(path),
            source_type="image",
            frame_index=None,
            timestamp_sec=None,
            bbox=[float(x) for x in f.bbox],
            det_score=float(f.det_score),
            embedding=np.asarray(f.normed_embedding, dtype=np.float32),
            landmarks=np.asarray(lmk, dtype=np.float32),
            source_sha256=file_hash,
        )
        rec.face_uid = uid_counter[0]
        uid_counter[0] += 1
        if live_dir is not None:
            save_live_preview(img, rec, live_dir)
        records.append(rec)
    return img, records


def process_video_file(app, path: Path, file_hash: str,
                       frame_step: int,
                       uid_counter: list[int],
                       live_dir: Path | None = None
                       ) -> list[tuple[np.ndarray, list[FaceRecord]]]:
    """Estrae frame del video con step `frame_step` e processa ognuno.

    Ritorna una lista di tuple (frame_bgr, [records_di_quel_frame]).
    Stampa anche un avanzamento periodico per non lasciare l'utente al buio
    su file lunghi (utile soprattutto in CPU mode).
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return []
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_s = total_frames / fps if total_frames else 0.0
    n_to_process = ((total_frames + frame_step - 1) // frame_step) if total_frames else 0
    print(f"    video: {total_frames} frame, "
          f"{duration_s/60:.1f} min @ {fps:.1f} fps "
          f"-> elaborer\u00f2 ~{n_to_process} frame (step={frame_step})",
          flush=True)

    results: list[tuple[np.ndarray, list[FaceRecord]]] = []
    idx = 0
    processed = 0
    faces_total = 0
    t_start = time.time()
    next_log = 10  # primo log dopo 10 frame processati, poi ogni 25

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % frame_step == 0:
            faces = app.get(frame)
            if faces:
                ts = idx / fps
                recs = []
                for f in faces:
                    lmk = getattr(f, "landmark_2d_106", None)
                    if lmk is None:
                        lmk = f.kps
                    rec = FaceRecord(
                        source_path=str(path),
                        source_type="video",
                        frame_index=idx,
                        timestamp_sec=ts,
                        bbox=[float(x) for x in f.bbox],
                        det_score=float(f.det_score),
                        embedding=np.asarray(f.normed_embedding, dtype=np.float32),
                        landmarks=np.asarray(lmk, dtype=np.float32),
                        source_sha256=file_hash,
                    )
                    rec.face_uid = uid_counter[0]
                    uid_counter[0] += 1
                    if live_dir is not None:
                        save_live_preview(frame, rec, live_dir)
                    recs.append(rec)
                results.append((frame.copy(), recs))
                faces_total += len(recs)
            processed += 1

            if processed >= next_log and n_to_process > 0:
                pct = processed * 100.0 / n_to_process
                elapsed = time.time() - t_start
                rate = processed / elapsed if elapsed > 0 else 0.0
                eta = (n_to_process - processed) / rate if rate > 0 else 0.0
                print(f"      frame {processed}/{n_to_process} ({pct:5.1f}%)  "
                      f"visi finora: {faces_total}  "
                      f"{rate:.2f} fps  ETA {int(eta)}s",
                      flush=True)
                next_log = processed + 25
        idx += 1
    cap.release()
    elapsed = time.time() - t_start
    print(f"    done video in {elapsed:.1f}s, frame con visi: {len(results)}, "
          f"visi totali: {faces_total}", flush=True)
    return results


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------

def cluster_faces(records: list[FaceRecord], eps: float, min_samples: int) -> None:
    """Assegna in-place record.cluster_id usando DBSCAN su embedding L2-normalizzati
    con metrica coseno."""
    if not records:
        return
    X = np.stack([r.embedding for r in records]).astype(np.float32)
    # gli embedding di InsightFace sono già normed; assicuriamoci comunque
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    X = X / norms
    print(f"[*] Clustering su {len(records)} visi (eps={eps}, min_samples={min_samples})...",
          flush=True)
    db = DBSCAN(eps=eps, min_samples=min_samples, metric="cosine").fit(X)
    labels = db.labels_
    # rimappiamo le label per averle compatte e ordinate per frequenza decrescente
    unique, counts = np.unique(labels[labels >= 0], return_counts=True)
    order = unique[np.argsort(-counts)]
    remap = {old: new for new, old in enumerate(order)}
    for r, l in zip(records, labels):
        r.cluster_id = remap[l] if l in remap else -1
    n_clusters = len(remap)
    n_noise = int((labels == -1).sum())
    print(f"[+] Cluster trovati: {n_clusters}, visi non classificati: {n_noise}",
          flush=True)


# ---------------------------------------------------------------------------
# Generazione report HTML
# ---------------------------------------------------------------------------

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="it">
<head>
<meta charset="utf-8">
<title>Face Classification Report</title>
<style>
  :root {
    --bg: #0e1014;
    --bg-2: #161a20;
    --bg-3: #1d232c;
    --fg: #e8eaed;
    --fg-dim: #9aa3ad;
    --accent: #ffeb00;
    --accent-2: #ffb300;
    --border: #2a313b;
    --danger: #ff5555;
    --ok: #5fdc7a;
  }
  * { box-sizing: border-box; }
  html, body { margin:0; padding:0; background:var(--bg); color:var(--fg);
               font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto,
               "Helvetica Neue", Arial, sans-serif; line-height: 1.45; }
  header { position:sticky; top:0; z-index:50; background:var(--bg-2);
           border-bottom:1px solid var(--border); padding:14px 22px;
           display:flex; align-items:center; gap:18px; flex-wrap:wrap; }
  header h1 { margin:0; font-size:18px; font-weight:600; letter-spacing:.3px; }
  header h1 .y { color: var(--accent); }
  .meta { color: var(--fg-dim); font-size:12px; }
  .modes { margin-left:auto; display:flex; gap:8px; }
  .modes button { background:var(--bg-3); border:1px solid var(--border);
                  color:var(--fg); padding:8px 14px; border-radius:6px;
                  cursor:pointer; font-size:13px; font-weight:500;
                  transition: all .15s ease; }
  .modes button:hover { border-color: var(--accent); }
  .modes button.active { background: var(--accent); color:#111;
                         border-color: var(--accent); }
  main { padding: 22px; max-width: 1500px; margin: 0 auto; }
  .summary { display:grid; grid-template-columns: repeat(auto-fit, minmax(150px,1fr));
             gap:10px; margin-bottom: 22px; }
  .stat { background:var(--bg-2); border:1px solid var(--border);
          border-radius:8px; padding:12px 14px; }
  .stat .label { font-size:11px; color:var(--fg-dim); text-transform:uppercase;
                 letter-spacing:.6px; }
  .stat .value { font-size:22px; font-weight:600; margin-top:4px; }
  .stat .value.y { color: var(--accent); }
  .cluster { background:var(--bg-2); border:1px solid var(--border);
             border-radius:10px; margin-bottom:18px; overflow:hidden; }
  .cluster > header.ch { position:static; background:var(--bg-3);
                         padding:12px 18px; border-bottom:1px solid var(--border);
                         display:flex; align-items:center; gap:14px; cursor:pointer; }
  .cluster > header.ch h2 { margin:0; font-size:16px; }
  .cluster > header.ch .badge { background:var(--accent); color:#111;
                                padding:2px 8px; border-radius:10px;
                                font-size:11px; font-weight:600; }
  .cluster > header.ch .caret { margin-left:auto; color:var(--fg-dim);
                                transition: transform .2s; }
  .cluster.collapsed > header.ch .caret { transform: rotate(-90deg); }
  .cluster.collapsed .faces { display:none; }
  .faces { display:grid; grid-template-columns: repeat(auto-fill, minmax(360px,1fr));
           gap:12px; padding:14px; }
  .face { background:var(--bg-3); border:1px solid var(--border);
          border-radius:8px; padding:10px; }
  .face .pair { display:grid; grid-template-columns: 1fr 1fr; gap:6px; }
  .face .pair figure { margin:0; }
  .face .pair img { width:100%; height:auto; display:block; border-radius:4px;
                    background:#000; }
  .face .pair figcaption { font-size:10px; color:var(--fg-dim);
                           text-align:center; padding-top:3px; letter-spacing:.4px;
                           text-transform: uppercase; }
  .face .info { font-size:11.5px; color:var(--fg-dim); margin-top:8px;
                line-height:1.55; word-break: break-all; }
  .face .info b { color: var(--fg); font-weight:500; }
  .face .info .hash { font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
                      font-size:10.5px; color: var(--accent-2); }
  .forensic-only { display:none; }
  body.forensic .forensic-only { display: block; }
  body.forensic .normal-only { display: none; }
  footer { color: var(--fg-dim); font-size:11px; text-align:center;
           padding: 30px 0 18px; border-top:1px solid var(--border); margin-top:30px; }
  .legend { font-size:12px; color: var(--fg-dim); }
  .legend .sw { display:inline-block; width:10px; height:10px; background:var(--accent);
                vertical-align:middle; margin-right:6px; border-radius:2px; }
  /* Nome custom cluster */
  .cname { color: var(--accent); }
  .cname .orig { color: var(--fg-dim); font-weight: 400; font-size: .8em; opacity:.75; margin-left:6px; }
  /* Modal editor nomi */
  .modal-bg { position:fixed; inset:0; background:rgba(0,0,0,.65); z-index:200;
              display:none; align-items:center; justify-content:center; }
  .modal-bg.show { display:flex; }
  .modal { background:var(--bg-2); border:1px solid var(--border); border-radius:10px;
           width:min(640px, 92vw); max-height:86vh; display:flex; flex-direction:column; }
  .modal header { background:var(--bg-3); padding:12px 16px; border-bottom:1px solid var(--border);
                  border-radius:10px 10px 0 0; display:flex; align-items:center; }
  .modal header h3 { margin:0; font-size:15px; }
  .modal header button.x { margin-left:auto; background:transparent; border:none;
                           color:var(--fg-dim); font-size:18px; cursor:pointer; }
  .modal .body { padding:14px 16px; overflow:auto; }
  .modal .body .row { display:flex; align-items:center; gap:10px; margin-bottom:8px; }
  .modal .body .row label { color:var(--fg-dim); font-size:12px; width:90px; flex-shrink:0; }
  .modal .body .row input { flex:1; background:var(--bg-3); border:1px solid var(--border);
                            color:var(--fg); padding:6px 10px; border-radius:5px;
                            font-size:13px; font-family: inherit; }
  .modal .body .row input:focus { outline:none; border-color: var(--accent); }
  .modal .body .row .cnt { color:var(--fg-dim); font-size:11px; width:60px; text-align:right; }
  .modal footer { padding:10px 16px; border-top:1px solid var(--border);
                  display:flex; gap:8px; justify-content:flex-end; background:var(--bg-3);
                  border-radius:0 0 10px 10px; }
  .modal footer button { background:var(--bg-2); border:1px solid var(--border);
                         color:var(--fg); padding:7px 14px; border-radius:6px; cursor:pointer;
                         font-size:13px; }
  .modal footer button.primary { background:var(--accent); color:#111; border-color:var(--accent);
                                  font-weight:600; }
  .modal footer button:hover { border-color: var(--accent); }
</style>
</head>
<body class="normal">
<header>
  <h1>Face Classification <span class="y">Report</span></h1>
  <span class="meta">Generato il __GENERATED_AT__</span>
  <span class="legend"><span class="sw"></span>tag &amp; landmark in giallo acceso</span>
  <div class="modes">
    <button id="btn-normal" class="active" onclick="setMode('normal')">Modalit&agrave; Normale</button>
    <button id="btn-forensic" onclick="setMode('forensic')">Modalit&agrave; Forensic</button>
    <button onclick="openNameEditor()" title="Rinomina gli ID dei cluster">&#9998; Modifica nomi</button>
  </div>
</header>
<main>
  <section class="summary">
    <div class="stat"><div class="label">File analizzati</div><div class="value">__N_FILES__</div></div>
    <div class="stat"><div class="label">Visi rilevati</div><div class="value">__N_FACES__</div></div>
    <div class="stat"><div class="label">Identit&agrave; (cluster)</div><div class="value y">__N_CLUSTERS__</div></div>
    <div class="stat"><div class="label">Non classificati</div><div class="value">__N_NOISE__</div></div>
    <div class="stat"><div class="label">Durata analisi</div><div class="value">__ELAPSED__</div></div>
  </section>
  __CLUSTERS_HTML__
</main>
<footer>
  Report generato con InsightFace (modello buffalo_l, ArcFace) &middot; clustering DBSCAN coseno.<br>
  In modalit&agrave; Forensic le immagini sono ricompresse JPEG q=__Q_FORENSIC__ e accompagnate dagli hash SHA-256 di file originale e immagine annotata.
</footer>

<div id="name-modal" class="modal-bg" onclick="if(event.target===this) closeNameEditor()">
  <div class="modal">
    <header>
      <h3>Rinomina identit&agrave;</h3>
      <button class="x" onclick="closeNameEditor()">&times;</button>
    </header>
    <div class="body" id="name-modal-body">
      <!-- popolato da JS -->
    </div>
    <footer>
      <button onclick="closeNameEditor()">Annulla</button>
      <button onclick="resetClusterNames()">Reset</button>
      <button class="primary" onclick="saveClusterNames()">Applica</button>
      <button class="primary" onclick="downloadRenamedHtml()" title="Salva un nuovo file HTML con i nomi applicati">&#8681; Scarica HTML</button>
    </footer>
  </div>
</div>

<script>
  // ===== Mappa nomi cluster =====
  // Modificabile dall'editor o sostituita dalla GUI via str-replace.
  let CLUSTER_NAMES = {};

  function applyClusterNames() {
    document.querySelectorAll('h2[data-cluster-title]').forEach(function(el){
      const id = el.getAttribute('data-cluster-title');
      const orig = el.getAttribute('data-orig-title') || el.textContent.trim();
      if (!el.getAttribute('data-orig-title')) {
        el.setAttribute('data-orig-title', orig);
      }
      if (CLUSTER_NAMES[id] && CLUSTER_NAMES[id].trim().length > 0) {
        el.innerHTML = '<span class="cname">' + escapeHtml(CLUSTER_NAMES[id])
                       + '<span class="orig">[' + escapeHtml(orig) + ']</span></span>';
      } else {
        el.textContent = orig;
      }
    });
  }

  function escapeHtml(s) {
    return s.replace(/[&<>"']/g, function(c){
      return ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'})[c];
    });
  }

  // ===== Editor nomi (modal) =====
  function openNameEditor() {
    const body = document.getElementById('name-modal-body');
    body.innerHTML = '';
    const titles = document.querySelectorAll('h2[data-cluster-title]');
    titles.forEach(function(el){
      const id = el.getAttribute('data-cluster-title');
      if (id === '-1') return;  // skip non classificati
      const cluster = el.closest('.cluster');
      const nFaces = cluster ? cluster.querySelectorAll('.face').length : 0;
      const row = document.createElement('div');
      row.className = 'row';
      row.innerHTML = '<label>ID ' + (parseInt(id,10).toString().padStart(3,'0')) + '</label>'
        + '<input type="text" data-cid="' + escapeHtml(id) + '" '
        + 'value="' + escapeHtml(CLUSTER_NAMES[id] || '') + '" '
        + 'placeholder="Nome (es. Mario Rossi)">'
        + '<span class="cnt">' + nFaces + ' visi</span>';
      body.appendChild(row);
    });
    document.getElementById('name-modal').classList.add('show');
    const firstInput = body.querySelector('input');
    if (firstInput) firstInput.focus();
  }

  function closeNameEditor() {
    document.getElementById('name-modal').classList.remove('show');
  }

  function saveClusterNames() {
    const inputs = document.querySelectorAll('#name-modal-body input');
    const newMap = {};
    inputs.forEach(function(inp){
      const cid = inp.getAttribute('data-cid');
      const v = inp.value.trim();
      if (v) newMap[cid] = v;
    });
    CLUSTER_NAMES = newMap;
    applyClusterNames();
    closeNameEditor();
  }

  function resetClusterNames() {
    document.querySelectorAll('#name-modal-body input').forEach(function(inp){ inp.value = ''; });
  }

  function downloadRenamedHtml() {
    // Genera una copia dell'HTML con CLUSTER_NAMES persistito
    saveClusterNames();
    const inputs = document.querySelectorAll('#name-modal-body input');
    const map = {};
    document.querySelectorAll('h2[data-cluster-title]').forEach(function(el){
      const id = el.getAttribute('data-cluster-title');
      if (CLUSTER_NAMES[id]) map[id] = CLUSTER_NAMES[id];
    });
    // Prendiamo l'HTML completo e patchamo l'inizializzazione di CLUSTER_NAMES
    let htmlStr = '<!DOCTYPE html>\n' + document.documentElement.outerHTML;
    const json = JSON.stringify(map);
    const before = htmlStr;
    htmlStr = htmlStr.replace(/let CLUSTER_NAMES = \{[^}]*\};/, 'let CLUSTER_NAMES = ' + json + ';');
    if (htmlStr === before) {
      // fallback: cerca con doppi apici
      htmlStr = htmlStr.replace(/let CLUSTER_NAMES = .*?;/, 'let CLUSTER_NAMES = ' + json + ';');
    }
    const blob = new Blob([htmlStr], { type: 'text/html;charset=utf-8' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'report_named.html';
    document.body.appendChild(a); a.click(); document.body.removeChild(a);
    setTimeout(function(){ URL.revokeObjectURL(a.href); }, 1500);
  }

  // ===== Modalit\u00e0 normale/forensic =====
  function setMode(m) {
    document.body.classList.remove('normal','forensic');
    document.body.classList.add(m);
    document.getElementById('btn-normal').classList.toggle('active', m==='normal');
    document.getElementById('btn-forensic').classList.toggle('active', m==='forensic');
    document.querySelectorAll('img[data-src-normal]').forEach(function(img){
      img.src = (m==='forensic') ? img.dataset.srcForensic : img.dataset.srcNormal;
    });
  }
  // toggle cluster
  document.querySelectorAll('.cluster > header.ch').forEach(function(h){
    h.addEventListener('click', function(ev){
      // non collassare quando il click parte da un input/bottone
      if (ev.target.closest('input,button')) return;
      h.parentElement.classList.toggle('collapsed');
    });
  });
  // ESC chiude il modal
  document.addEventListener('keydown', function(ev){
    if (ev.key === 'Escape') closeNameEditor();
  });
  // init
  setMode('normal');
  applyClusterNames();
</script>
</body>
</html>
"""


def _fmt_ts(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds - h * 3600 - m * 60
    return f"{h:02d}:{m:02d}:{s:06.3f}"


def render_face_card(rec: FaceRecord, face_index: int) -> str:
    src_name = html.escape(Path(rec.source_path).name)
    src_full = html.escape(rec.source_path)
    if rec.source_type == "video":
        provenance = (f"<b>Sorgente:</b> {src_name} (video)<br>"
                      f"<b>Frame:</b> {rec.frame_index} &middot; "
                      f"<b>Timestamp:</b> {_fmt_ts(rec.timestamp_sec)}")
    else:
        provenance = f"<b>Sorgente:</b> {src_name} (immagine)"

    bbox_str = ", ".join(f"{v:.0f}" for v in rec.bbox)

    return f"""
    <div class="face">
      <div class="pair">
        <figure>
          <img data-src-normal="data:image/jpeg;base64,{rec.original_b64_normal}"
               data-src-forensic="data:image/jpeg;base64,{rec.original_b64_forensic}"
               alt="originale">
          <figcaption>Originale</figcaption>
        </figure>
        <figure>
          <img data-src-normal="data:image/jpeg;base64,{rec.annotated_b64_normal}"
               data-src-forensic="data:image/jpeg;base64,{rec.annotated_b64_forensic}"
               alt="annotato">
          <figcaption>Tag + Landmark</figcaption>
        </figure>
      </div>
      <div class="info">
        {provenance}<br>
        <b>Percorso:</b> <span style="font-size:10.5px">{src_full}</span><br>
        <b>BBox:</b> [{bbox_str}] &middot; <b>Det. score:</b> {rec.det_score:.3f}<br>
        <span class="forensic-only">
          <b>SHA-256 file:</b> <span class="hash">{rec.source_sha256}</span><br>
          <b>SHA-256 immagine annotata:</b> <span class="hash">{rec.annotated_sha256}</span>
        </span>
      </div>
    </div>
    """


def render_cluster(cluster_id: int, records: list[FaceRecord]) -> str:
    title = (f"Identit&agrave; #{cluster_id:03d}" if cluster_id >= 0
             else "Visi non classificati")
    badge = f"{len(records)} viso/i"
    cards = "\n".join(render_face_card(r, i) for i, r in enumerate(records))
    collapsed_class = "" if cluster_id < 3 else "collapsed"   # primi 3 aperti
    return f"""
    <section class="cluster {collapsed_class}" data-cluster-id="{cluster_id}">
      <header class="ch">
        <h2 data-cluster-title="{cluster_id}">{title}</h2>
        <span class="badge">{badge}</span>
        <span class="caret">&#9662;</span>
      </header>
      <div class="faces">
        {cards}
      </div>
    </section>
    """


def generate_html_report(records: list[FaceRecord], n_files_scanned: int,
                         elapsed_sec: float, out_path: Path) -> None:
    # Raggruppa per cluster_id, mostrando prima i cluster reali e poi i noise (-1)
    clusters: dict[int, list[FaceRecord]] = {}
    for r in records:
        clusters.setdefault(r.cluster_id, []).append(r)

    ordered_keys = sorted([k for k in clusters if k >= 0])
    if -1 in clusters:
        ordered_keys.append(-1)

    cluster_blocks = "\n".join(render_cluster(k, clusters[k]) for k in ordered_keys)

    n_clusters = sum(1 for k in clusters if k >= 0)
    n_noise = len(clusters.get(-1, []))
    elapsed_str = f"{int(elapsed_sec // 60)}m {elapsed_sec % 60:.1f}s"

    out = (HTML_TEMPLATE
           .replace("__GENERATED_AT__",
                    datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S %Z"))
           .replace("__N_FILES__", str(n_files_scanned))
           .replace("__N_FACES__", str(len(records)))
           .replace("__N_CLUSTERS__", str(n_clusters))
           .replace("__N_NOISE__", str(n_noise))
           .replace("__ELAPSED__", elapsed_str)
           .replace("__Q_FORENSIC__", str(QUALITY_FORENSIC))
           .replace("__CLUSTERS_HTML__", cluster_blocks))

    out_path.write_text(out, encoding="utf-8")
    print(f"[+] Report HTML scritto in: {out_path}", flush=True)


# ---------------------------------------------------------------------------
# Pipeline principale
# ---------------------------------------------------------------------------

def crop_with_padding(img: np.ndarray, bbox, padding_ratio: float = 0.35) -> np.ndarray:
    """Ritaglia un crop attorno al volto con un po' di contesto.
    Usato per ridurre la dimensione delle immagini nel report (e i tempi di
    base64 encoding) senza perdere il viso e il suo intorno."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = bbox
    bw = x2 - x1
    bh = y2 - y1
    px = bw * padding_ratio
    py = bh * padding_ratio
    cx1 = int(max(0, x1 - px))
    cy1 = int(max(0, y1 - py))
    cx2 = int(min(w, x2 + px))
    cy2 = int(min(h, y2 + py))
    return img[cy1:cy2, cx1:cx2].copy(), (cx1, cy1)


def adjust_for_crop(bbox, landmarks, offset):
    ox, oy = offset
    new_bbox = [bbox[0] - ox, bbox[1] - oy, bbox[2] - ox, bbox[3] - oy]
    new_lmk = landmarks.copy()
    new_lmk[:, 0] -= ox
    new_lmk[:, 1] -= oy
    return new_bbox, new_lmk


def resize_max_side(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    m = max(h, w)
    if m <= max_side:
        return img
    scale = max_side / m
    return cv2.resize(img, (int(w * scale), int(h * scale)),
                      interpolation=cv2.INTER_AREA)


def save_live_preview(frame: np.ndarray, rec: "FaceRecord", live_dir: Path,
                      max_side: int = 180) -> None:
    """Salva una mini-preview annotata del viso in `live_dir/face_NNNNNN.jpg`.
    Usata per la preview live nella GUI: il file viene scritto subito
    appena il viso viene rilevato, prima ancora del clustering.
    Errori silenziati: non deve mai bloccare il processing.
    """
    try:
        crop, (ox, oy) = crop_with_padding(frame, rec.bbox, padding_ratio=0.35)
        if crop.size == 0:
            return
        bbox_in_crop = [rec.bbox[0] - ox, rec.bbox[1] - oy,
                        rec.bbox[2] - ox, rec.bbox[3] - oy]
        lmk_in_crop = rec.landmarks.copy()
        lmk_in_crop[:, 0] -= ox
        lmk_in_crop[:, 1] -= oy
        draw_landmarks(crop, lmk_in_crop)
        draw_corner_box(crop, bbox_in_crop)
        crop = resize_max_side(crop, max_side)
        # nome temporaneo + rename atomico per evitare letture parziali dalla GUI
        out_final = live_dir / f"face_{rec.face_uid:06d}.jpg"
        out_tmp = live_dir / f".tmp_{rec.face_uid:06d}.jpg"
        cv2.imwrite(str(out_tmp), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        os.replace(out_tmp, out_final)
    except Exception:
        pass


def render_record_assets(rec: FaceRecord, full_frame: np.ndarray,
                         all_faces_in_frame, all_cluster_ids,
                         max_side_normal: int = 800,
                         max_side_forensic: int = 600) -> None:
    """Genera e popola le 4 versioni base64 + hash dell'annotata.

    Strategia: invece di salvare l'intero frame per ogni viso (costoso),
    salviamo un crop attorno al viso che dia comunque contesto. Sull'annotata
    disegniamo soltanto le annotazioni del viso target.
    """
    # crop originale attorno al viso target
    orig_crop, offset = crop_with_padding(full_frame, rec.bbox, padding_ratio=0.45)
    # crop annotato: prendiamo lo stesso ritaglio dal frame *intero annotato*
    # così se nello stesso ritaglio compaiono altri visi vediamo anche i loro tag.
    annot_full = annotate_frame(full_frame, all_faces_in_frame, all_cluster_ids)
    annot_crop = annot_full[offset[1]:offset[1] + orig_crop.shape[0],
                            offset[0]:offset[0] + orig_crop.shape[1]].copy()

    # downscale per il report
    orig_norm = resize_max_side(orig_crop, max_side_normal)
    annot_norm = resize_max_side(annot_crop, max_side_normal)
    orig_fore = resize_max_side(orig_crop, max_side_forensic)
    annot_fore = resize_max_side(annot_crop, max_side_forensic)

    rec.original_b64_normal, _   = encode_jpeg_b64(orig_norm,  QUALITY_NORMAL)
    rec.annotated_b64_normal, ann_norm_raw = encode_jpeg_b64(annot_norm, QUALITY_NORMAL)
    rec.original_b64_forensic, _ = encode_jpeg_b64(orig_fore,  QUALITY_FORENSIC)
    rec.annotated_b64_forensic, ann_fore_raw = encode_jpeg_b64(annot_fore, QUALITY_FORENSIC)

    # Hash dell'immagine annotata (versione normale) per chain-of-custody
    rec.annotated_sha256 = sha256_of_bytes(ann_norm_raw)


def run(args) -> int:
    src_root = Path(args.source).expanduser().resolve()
    if not src_root.exists():
        print(f"[!] Sorgente non trovata: {src_root}", file=sys.stderr)
        return 2
    out_dir = Path(args.output).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "report.html"

    # Live preview directory (per GUI / live view)
    live_dir: Path | None = None
    if args.live_dir:
        live_dir = Path(args.live_dir).expanduser().resolve()
        live_dir.mkdir(parents=True, exist_ok=True)
        print(f"[*] Live preview dir: {live_dir}", flush=True)

    app = init_model(det_size=args.det_size, ctx_id=args.gpu)

    files = list(iter_media_files(src_root)) if src_root.is_dir() else [src_root]
    print(f"[*] File multimediali trovati: {len(files)}", flush=True)

    all_records: list[FaceRecord] = []
    scenes: list[tuple[np.ndarray, list[FaceRecord]]] = []
    uid_counter = [0]   # contatore mutable condiviso

    t0 = time.time()
    for i, fp in enumerate(files, 1):
        ext = fp.suffix.lower()
        print(f"[{i}/{len(files)}] {fp.name}", flush=True)
        try:
            file_hash = sha256_of_file(fp)
        except Exception as e:
            print(f"    [!] Hash fallito: {e}", file=sys.stderr)
            continue

        try:
            if ext in IMAGE_EXTS:
                img, recs = process_image_file(app, fp, file_hash,
                                               uid_counter, live_dir)
                if img is None:
                    continue
                if recs:
                    scenes.append((img, recs))
                    all_records.extend(recs)
            elif ext in VIDEO_EXTS:
                pairs = process_video_file(app, fp, file_hash, args.frame_step,
                                           uid_counter, live_dir)
                for fr, recs in pairs:
                    if recs:
                        scenes.append((fr, recs))
                        all_records.extend(recs)
        except Exception as e:
            print(f"    [!] Errore processando {fp.name}: {e}", file=sys.stderr)
            continue

    if not all_records:
        print("[!] Nessun viso rilevato in nessun file.", file=sys.stderr)
        generate_html_report([], len(files), time.time() - t0, report_path)
        return 0

    # Clustering globale
    cluster_faces(all_records, eps=args.eps, min_samples=args.min_samples)

    # Render asset per ogni record
    print("[*] Rendering immagini per il report...", flush=True)
    for scene_idx, (frame, recs) in enumerate(scenes, 1):
        cluster_ids = [r.cluster_id for r in recs]
        for r in recs:
            render_record_assets(r, frame, recs, cluster_ids)
        if scene_idx % 20 == 0:
            print(f"    ...rendering scena {scene_idx}/{len(scenes)}", flush=True)

    elapsed = time.time() - t0

    # Dump JSON: emesso SEMPRE quando c'è una live_dir (la GUI ne ha bisogno),
    # oppure quando l'utente lo richiede esplicitamente con --json.
    if args.json or live_dir is not None:
        json_path = out_dir / "report.json"
        slim = []
        for r in all_records:
            slim.append({
                "face_uid": r.face_uid,
                "source_path": r.source_path,
                "source_type": r.source_type,
                "frame_index": r.frame_index,
                "timestamp_sec": r.timestamp_sec,
                "bbox": r.bbox,
                "det_score": r.det_score,
                "cluster_id": r.cluster_id,
                "source_sha256": r.source_sha256,
                "annotated_sha256": r.annotated_sha256,
            })
        json_path.write_text(json.dumps(slim, indent=2, ensure_ascii=False),
                             encoding="utf-8")
        print(f"[+] Metadata JSON: {json_path}", flush=True)

    generate_html_report(all_records, len(files), elapsed, report_path)
    print(f"[OK] Completato in {elapsed:.1f}s. Apri: {report_path}", flush=True)
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Classificazione visi con ArcFace + report HTML "
                    "(modalit\u00e0 normale e forensic)."
    )
    p.add_argument("source", help="Directory (o singolo file) con immagini/video.")
    p.add_argument("-o", "--output", default="./face_report",
                   help="Directory di output (default: ./face_report).")
    p.add_argument("--frame-step", type=int, default=DEFAULT_VIDEO_FRAME_STEP,
                   help=f"Estrai 1 frame ogni N frame nei video (default {DEFAULT_VIDEO_FRAME_STEP}).")
    p.add_argument("--eps", type=float, default=DEFAULT_DBSCAN_EPS,
                   help=f"Soglia DBSCAN (distanza coseno) (default {DEFAULT_DBSCAN_EPS}).")
    p.add_argument("--min-samples", type=int, default=DEFAULT_MIN_SAMPLES,
                   help=f"min_samples DBSCAN (default {DEFAULT_MIN_SAMPLES}).")
    p.add_argument("--det-size", type=int, default=640,
                   help="Dimensione input detector (default 640).")
    p.add_argument("--gpu", type=int, default=0,
                   help="ctx_id GPU (0,1,...) oppure -1 per CPU (default 0).")
    p.add_argument("--json", action="store_true",
                   help="Salva anche report.json con i metadata.")
    p.add_argument("--live-dir", default=None,
                   help="Cartella in cui salvare mini-preview annotate dei visi "
                        "in tempo reale (per integrazione con GUI).")
    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
