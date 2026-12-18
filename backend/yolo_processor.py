"""YOLO + OpenCV crowd video analyser.

Processes temporary video uploads, detects people with YOLOv8, estimates moving vs.
stationary/seated individuals, identifies congestion hotspots, generates a spatial
heatmap image, and produces zone-aware AI safety recommendations.
Original video files are never retained by this module (caller deletes them in finally).
"""

import math
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

MODEL_DIR = Path(__file__).resolve().parent / "models"
ARTIFACTS_DIR = Path(__file__).resolve().parent / "crowd_artifacts"
HEATMAPS_DIR = ARTIFACTS_DIR / "heatmaps"
YOLO_ONNX_PATH = MODEL_DIR / "yolov8n.onnx"

_YOLO_LOCK = threading.Lock()
_YOLO_NET = None
_YOLO_MODEL = None


def get_yolo_model():
    """Load and cache YOLOv8n ONNX network (via OpenCV DNN) with ultralytics fallback."""
    global _YOLO_NET, _YOLO_MODEL
    if YOLO_ONNX_PATH.exists():
        if _YOLO_NET is None:
            _YOLO_NET = cv2.dnn.readNetFromONNX(str(YOLO_ONNX_PATH))
        return _YOLO_NET

    if _YOLO_MODEL is None:
        from ultralytics import YOLO

        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        weights_path = MODEL_DIR / "yolov8n.pt"
        _YOLO_MODEL = YOLO(str(weights_path)) if weights_path.exists() else YOLO("yolov8n.pt")
    return _YOLO_MODEL


def detect_persons_yolo(
    frame: np.ndarray,
    conf_thresh: float = 0.28,
    iou_thresh: float = 0.45,
) -> List[Tuple[float, float, float, float, float]]:
    """Detect people using YOLOv8n ONNX via OpenCV DNN (returns (x1, y1, x2, y2, conf))."""
    h, w = frame.shape[:2]
    if h < 16 or w < 16:
        return []

    model_or_net = get_yolo_model()
    if isinstance(model_or_net, cv2.dnn.Net):
        input_size = 640
        scale = min(input_size / w, input_size / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        pad_x = (input_size - nw) // 2
        pad_y = (input_size - nh) // 2

        resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((input_size, input_size, 3), 114, dtype=np.uint8)
        canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized

        blob = cv2.dnn.blobFromImage(canvas, 1.0 / 255.0, (input_size, input_size), swapRB=True, crop=False)
        with _YOLO_LOCK:
            model_or_net.setInput(blob)
            raw_out = model_or_net.forward()

        # Shape (1, 84, 8400) -> transpose to (8400, 84); row[4] is COCO class 0 ('person')
        preds = np.squeeze(raw_out)
        if preds.ndim == 2 and preds.shape[0] == 84:
            preds = preds.T
        person_scores = preds[:, 4]
        mask = person_scores >= conf_thresh
        if not np.any(mask):
            return []

        filtered = preds[mask]
        scores = person_scores[mask]
        coords = filtered[:, :4].copy()
        # Handle ONNX models that export normalized [0..1] coords vs pixel [0..640] coords
        if float(np.max(coords)) <= 2.0:
            coords *= float(input_size)

        cx = coords[:, 0]
        cy = coords[:, 1]
        bw = coords[:, 2]
        bh = coords[:, 3]

        x1 = (cx - bw / 2.0 - pad_x) / scale
        y1 = (cy - bh / 2.0 - pad_y) / scale
        boxes_xywh = np.stack([x1, y1, bw / scale, bh / scale], axis=1).tolist()

        indices = cv2.dnn.NMSBoxes(boxes_xywh, scores.tolist(), conf_thresh, iou_thresh)
        if len(indices) == 0:
            return []

        out: List[Tuple[float, float, float, float, float]] = []
        for idx in np.array(indices).flatten():
            bx, by, b_w, b_h = boxes_xywh[idx]
            rx1 = float(np.clip(bx, 0, w - 1))
            ry1 = float(np.clip(by, 0, h - 1))
            rx2 = float(np.clip(bx + b_w, 0, w - 1))
            ry2 = float(np.clip(by + b_h, 0, h - 1))
            if rx2 > rx1 and ry2 > ry1:
                out.append((rx1, ry1, rx2, ry2, float(scores[idx])))
        return out

    # Fallback if ultralytics PT weights are used
    results = model_or_net.predict(frame, classes=[0], conf=conf_thresh, imgsz=640, verbose=False)
    out = []
    for res in results:
        if res.boxes is None:
            continue
        for (x1, y1, x2, y2), conf in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
            out.append((float(x1), float(y1), float(x2), float(y2), float(conf)))
    return out


def _enhance_low_light(frame: np.ndarray) -> np.ndarray:
    """Apply CLAHE luminance enhancement for dimly lit zones like B1-M2."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    enhanced_l = clahe.apply(l_chan)
    merged = cv2.merge((enhanced_l, a_chan, b_chan))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def _match_tracks(
    active_tracks: Dict[int, Dict[str, Any]],
    detections: List[Tuple[float, float, float, float]],
    frame_idx: int,
    max_dist: float,
    next_track_id: int,
) -> Tuple[Dict[int, Dict[str, Any]], int]:
    """Greedy nearest-centroid matching across sampled frames."""
    used_tracks = set()
    used_dets = set()
    pairs: List[Tuple[float, int, int]] = []

    for tid, tr in active_tracks.items():
        if frame_idx - tr["last_frame"] > 3:
            continue
        tx, ty = tr["last_pos"]
        for d_idx, (cx, cy, _, _) in enumerate(detections):
            dist = math.hypot(cx - tx, cy - ty)
            if dist <= max_dist:
                pairs.append((dist, tid, d_idx))

    pairs.sort(key=lambda item: item[0])
    for _, tid, d_idx in pairs:
        if tid in used_tracks or d_idx in used_dets:
            continue
        cx, cy, _, _ = detections[d_idx]
        tr = active_tracks[tid]
        tr["positions"].append((cx, cy))
        tr["last_pos"] = (cx, cy)
        tr["last_frame"] = frame_idx
        used_tracks.add(tid)
        used_dets.add(d_idx)

    for d_idx, (cx, cy, _, _) in enumerate(detections):
        if d_idx not in used_dets:
            active_tracks[next_track_id] = {
                "positions": [(cx, cy)],
                "last_pos": (cx, cy),
                "last_frame": frame_idx,
            }
            next_track_id += 1

    return active_tracks, next_track_id


def _classify_density(
    max_count: int,
    avg_count: float,
    moving_ratio: float,
    zone_info: Dict[str, Any],
) -> str:
    """Classify crowd density while avoiding false alarms on seated stair/canteen crowds."""
    effective = max(max_count, int(round(avg_count * 1.15)))
    # Seated/mixed zones (e.g. Library Stairs, Canteens) allow higher static occupancy
    # before escalating to High/Critical unless moving density is also elevated.
    if zone_info.get("seating_mixed") and moving_ratio < 0.35:
        if effective <= 12:
            return "Low"
        if effective <= 28:
            return "Moderate"
        if effective <= 50:
            return "High"
        return "Critical"

    if effective <= 8:
        return "Low"
    if effective <= 20:
        return "Moderate"
    if effective <= 40:
        return "High"
    return "Critical"


def _describe_hotspots(density_grid: np.ndarray) -> str:
    """Identify top congestion grid regions in human-readable form."""
    total_mass = float(density_grid.sum())
    if total_mass <= 0:
        return "No notable congestion hotspots detected."

    # Divide into 3x3 spatial sectors
    h, w = density_grid.shape
    row_names = ["Upper", "Middle", "Lower"]
    col_names = ["Left", "Center", "Right"]
    sectors = []
    for r in range(3):
        for c in range(3):
            y0, y1 = int(r * h / 3), int((r + 1) * h / 3)
            x0, x1 = int(c * w / 3), int((c + 1) * w / 3)
            mass = float(density_grid[y0:y1, x0:x1].sum())
            share = (mass / total_mass) * 100.0
            sectors.append((share, f"{row_names[r]}-{col_names[c]}"))

    sectors.sort(reverse=True, key=lambda s: s[0])
    top = [f"{name} ({share:.0f}%)" for share, name in sectors[:2] if share >= 14.0]
    if not top:
        return "Crowd evenly distributed across frame."
    return "Primary congestion in " + ", ".join(top)


def _generate_recommendations(
    zone_info: Dict[str, Any],
    crowd_level: str,
    max_count: int,
    moving_count: int,
    stationary_count: int,
    congestion_areas: str,
) -> str:
    """Generate actionable, zone-specific AI safety recommendations."""
    recs: List[str] = []
    category = zone_info.get("category", "other")
    zone_name = zone_info.get("zone_name", "Selected Zone")

    if crowd_level in ("High", "Critical"):
        recs.append(
            f"Deploy volunteer marshals to {zone_name} immediately (peak observed: {max_count} people)."
        )
        if category == "gate":
            recs.append(
                "Separate incoming and outgoing lanes with barricades and redirect overflow to secondary gates."
            )
        elif category == "canteen":
            recs.append(
                "Open additional service counters and enforce single-file queueing away from main walkway."
            )
        elif category == "auditorium":
            recs.append(
                "Hold entry batching at Auditorium Gateway and keep Spons/Desh access routes unobstructed."
            )
        else:
            recs.append(
                "Establish one-way pedestrian flow and keep stairways/corridors clear of standing bottlenecks."
            )
    elif crowd_level == "Moderate":
        recs.append(
            f"Maintain periodic volunteer monitoring at {zone_name}; current peak ({max_count}) is manageable."
        )
    else:
        recs.append(
            f"Normal conditions at {zone_name} (peak {max_count}); standard patrol schedule is sufficient."
        )

    if zone_info.get("seating_mixed") and stationary_count > moving_count:
        recs.append(
            f"Majority stationary/seated ({stationary_count} stationary vs {moving_count} moving): verify seating does not block walking paths or stairways."
        )
    elif moving_count > 0 and moving_count >= stationary_count:
        recs.append(
            f"Active pedestrian movement observed ({moving_count} moving vs {stationary_count} stationary); monitor flow direction around {congestion_areas.lower()}."
        )

    if zone_info.get("low_light"):
        recs.append(
            "Low-light zone note: improve ambient illumination here to maximize CCTV/YOLO detection accuracy and prevent trip hazards."
        )

    return " ".join(recs)


def _save_heatmap(
    base_frame: Optional[np.ndarray],
    density_grid: np.ndarray,
    zone_name: str,
    crowd_level: str,
    unique_count: Optional[int] = None,
) -> str:
    """Render and save a high-resolution spatial crowd heatmap PNG with density colorbar."""
    HEATMAPS_DIR.mkdir(parents=True, exist_ok=True)
    filename = f"heatmap_{uuid.uuid4().hex[:12]}.png"
    out_path = HEATMAPS_DIR / filename

    if base_frame is None:
        base_frame = np.full((720, 1280, 3), 24, dtype=np.uint8)

    bh, bw = base_frame.shape[:2]
    # Upscale cleanly to at least 1280px wide for crisp HD output
    if bw < 1280:
        scale_up = 1280.0 / float(bw)
        w = 1280
        h = int(round(bh * scale_up))
        hd_frame = cv2.resize(base_frame, (w, h), interpolation=cv2.INTER_LANCZOS4)
    else:
        w, h = bw, bh
        hd_frame = base_frame.copy()

    grid_resized = cv2.resize(density_grid.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    sigma = max(24.0, min(w, h) * 0.042)
    blurred = cv2.GaussianBlur(grid_resized, (0, 0), sigmaX=sigma, sigmaY=sigma)

    max_val = float(blurred.max())
    if max_val > 0:
        scaled = np.clip(blurred / max_val, 0.0, 1.0)
        # Gamma 0.72 makes both medium and high concentration zones stand out vividly
        gamma_scaled = np.power(scaled, 0.72)
        norm = np.uint8(np.clip(gamma_scaled * 255.0, 0, 255))
    else:
        norm = np.zeros((h, w), dtype=np.uint8)

    cmap = getattr(cv2, "COLORMAP_TURBO", cv2.COLORMAP_JET)
    color_map = cv2.applyColorMap(norm, cmap)
    alpha = np.clip((norm.astype(np.float32) / 255.0) * 0.78, 0.0, 0.78)
    alpha = np.where(norm > 10, alpha, 0.0)[..., None]

    # Slightly darken unheated background so glowing thermal hotspots pop cleanly
    darkened = (hd_frame.astype(np.float32) * 0.85)
    blended = (darkened * (1.0 - alpha) + color_map.astype(np.float32) * alpha).astype(np.uint8)

    # Add header bar + right-side thermal density colorbar legend
    header_h = 52
    legend_w = 110
    canvas = np.full((h + header_h, w + legend_w, 3), (15, 23, 42), dtype=np.uint8)
    canvas[header_h:header_h + h, :w] = blended

    cv2.rectangle(canvas, (0, 0), (w + legend_w, header_h), (11, 37, 69), -1)
    count_txt = f" | Unique People: {unique_count}" if unique_count is not None else ""
    banner = f"{zone_name}{count_txt} | Density: {crowd_level}"
    cv2.putText(
        canvas,
        banner[:86],
        (18, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.78,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    # Draw vertical colorbar
    bar_x0, bar_x1 = w + 22, w + 48
    bar_y0, bar_y1 = header_h + 40, header_h + h - 40
    bar_h = max(60, bar_y1 - bar_y0)
    grad = np.linspace(255, 0, bar_h, dtype=np.uint8)[:, None]
    grad_img = cv2.applyColorMap(np.repeat(grad, bar_x1 - bar_x0, axis=1), cmap)
    canvas[bar_y0:bar_y0 + bar_h, bar_x0:bar_x1] = grad_img
    cv2.rectangle(canvas, (bar_x0, bar_y0), (bar_x1, bar_y0 + bar_h), (203, 213, 225), 1)
    cv2.putText(canvas, "Peak", (bar_x1 + 8, bar_y0 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (248, 250, 252), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Med", (bar_x1 + 8, bar_y0 + bar_h // 2 + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (248, 250, 252), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Low", (bar_x1 + 8, bar_y0 + bar_h - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (248, 250, 252), 1, cv2.LINE_AA)

    cv2.imwrite(str(out_path), canvas, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    return filename


def analyse_video(
    video_path: Path,
    zone_info: Dict[str, Any],
    max_sampled_frames: int = 45,
) -> Dict[str, Any]:
    """Run YOLO person detection and movement analysis on a temporary video file."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Unable to open uploaded video file. Ensure it is a valid MP4/AVI/MOV/MKV video.")

    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        if fps <= 0 or math.isnan(fps):
            fps = 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration_sec = (total_frames / fps) if total_frames > 0 else 0.0

        # Sample evenly across the video (at most ~1.5 fps, capped at max_sampled_frames)
        if total_frames > 0:
            step = max(1, total_frames // max_sampled_frames)
            min_step_for_fps = max(1, int(round(fps * 0.7)))
            step = max(step, min_step_for_fps)
        else:
            step = max(1, int(round(fps)))

        get_yolo_model()
        conf_thresh = 0.20 if zone_info.get("low_light") else 0.28

        frame_counts: List[int] = []
        confidences: List[float] = []
        raw_detections = 0
        max_crowd_count = 0
        peak_timestamp_sec = 0.0
        base_frame: Optional[np.ndarray] = None
        density_grid: Optional[np.ndarray] = None

        active_tracks: Dict[int, Dict[str, Any]] = {}
        next_track_id = 1
        sample_idx = 0
        frame_idx = 0
        frame_diag = 1.0

        while sample_idx < max_sampled_frames:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % step != 0:
                frame_idx += 1
                continue

            h, w = frame.shape[:2]
            if base_frame is None:
                base_frame = frame.copy()
                density_grid = np.zeros((h, w), dtype=np.float32)
                frame_diag = math.hypot(w, h)

            proc_frame = _enhance_low_light(frame) if zone_info.get("low_light") else frame
            yolo_boxes = detect_persons_yolo(proc_frame, conf_thresh=conf_thresh)

            detections: List[Tuple[float, float, float, float]] = []
            for x1, y1, x2, y2, conf in yolo_boxes:
                cx = float((x1 + x2) / 2.0)
                cy = float((y1 + y2) / 2.0)
                bw = float(max(1.0, x2 - x1))
                bh = float(max(1.0, y2 - y1))
                detections.append((cx, cy, bw, bh))
                confidences.append(float(conf))

                # Accumulate spatial density at foot/torso center
                ix = int(np.clip(cx, 0, w - 1))
                iy = int(np.clip(y1 + 0.7 * bh, 0, h - 1))
                cv2.circle(density_grid, (ix, iy), max(8, int(bw * 0.45)), 1.0, -1)

            count = len(detections)
            raw_detections += count
            frame_counts.append(count)
            if count > max_crowd_count:
                max_crowd_count = count
                peak_timestamp_sec = round(frame_idx / fps, 1)

            max_match_dist = frame_diag * 0.08
            active_tracks, next_track_id = _match_tracks(
                active_tracks, detections, sample_idx, max_match_dist, next_track_id
            )

            sample_idx += 1
            frame_idx += 1

        if sample_idx == 0:
            raise ValueError("Uploaded video contained no readable frames.")

        if duration_sec == 0.0:
            duration_sec = round(frame_idx / fps, 1)

        # Estimate moving vs stationary individuals from multi-frame tracks
        moving_count = 0
        stationary_count = 0
        move_threshold = frame_diag * 0.025
        for tr in active_tracks.values():
            pts = tr["positions"]
            if len(pts) < 2:
                stationary_count += 1
                continue
            net_disp = math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1])
            path_len = sum(
                math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1])
                for i in range(1, len(pts))
            )
            if max(net_disp, path_len * 0.6) >= move_threshold:
                moving_count += 1
            else:
                stationary_count += 1

        tracked_unique = max(max_crowd_count, len(active_tracks))
        avg_crowd_count = round(sum(frame_counts) / len(frame_counts), 2)
        avg_conf = round((sum(confidences) / len(confidences)) * 100.0, 1) if confidences else 0.0
        total_tracked = max(1, moving_count + stationary_count)
        moving_ratio = moving_count / total_tracked

        crowd_level = _classify_density(max_crowd_count, avg_crowd_count, moving_ratio, zone_info)
        congestion_areas = _describe_hotspots(density_grid)

        if moving_count == 0 and stationary_count == 0:
            movement_summary = "No people detected across sampled frames."
        else:
            movement_summary = (
                f"{moving_count} moving ({(moving_count / total_tracked) * 100:.0f}%), "
                f"{stationary_count} stationary/seated ({(stationary_count / total_tracked) * 100:.0f}%)."
            )

        recommendations = _generate_recommendations(
            zone_info=zone_info,
            crowd_level=crowd_level,
            max_count=max_crowd_count,
            moving_count=moving_count,
            stationary_count=stationary_count,
            congestion_areas=congestion_areas,
        )

        heatmap_filename = _save_heatmap(
            base_frame=base_frame,
            density_grid=density_grid,
            zone_name=zone_info.get("zone_name", zone_info["zone_code"]),
            crowd_level=crowd_level,
        )

        notes = (
            f"Peak {max_crowd_count} at {peak_timestamp_sec:.1f}s | "
            f"Avg {avg_crowd_count:.1f}/frame | {movement_summary}"
        )

        return {
            "people_detected": int(tracked_unique),
            "max_crowd_count": int(max_crowd_count),
            "avg_crowd_count": float(avg_crowd_count),
            "raw_detections": int(raw_detections),
            "moving_count": int(moving_count),
            "stationary_count": int(stationary_count),
            "crowd_level": crowd_level,
            "confidence": float(avg_conf),
            "heatmap_filename": heatmap_filename,
            "congestion_areas": congestion_areas,
            "movement_summary": movement_summary,
            "recommendations": recommendations,
            "peak_timestamp_sec": float(peak_timestamp_sec),
            "duration_sec": round(float(duration_sec), 1),
            "frames_analysed": int(sample_idx),
            "notes": notes,
        }
    finally:
        cap.release()
