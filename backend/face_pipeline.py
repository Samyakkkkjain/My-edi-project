"""Shared Phase 1 pipeline: YOLOv8 person detection -> YuNet face detection -> SFace recognition."""

import math
import threading
import uuid
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from surveillance_db import (
    ALERT_SNAPSHOTS_DIR,
    FEST_SNAPSHOTS_DIR,
    create_fest_entry_log,
    create_surveillance_alert,
    load_active_enrolled_embeddings,
    load_fest_registered_embeddings,
    record_rule_based_attendance,
)
from yolo_processor import detect_persons_yolo

MODELS_DIR = Path(__file__).resolve().parent / "models"
YUNET_MODEL_PATH = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
SFACE_MODEL_PATH = MODELS_DIR / "face_recognition_sface_2021dec.onnx"

_FACE_LOCK = threading.Lock()
_YUNET = None
_SFACE = None


def _get_face_models():
    """Load YuNet face detector and SFace recognizer models lazily."""
    global _YUNET, _SFACE
    if _YUNET is None or _SFACE is None:
        if not YUNET_MODEL_PATH.exists() or not SFACE_MODEL_PATH.exists():
            raise FileNotFoundError(
                "YuNet/SFace ONNX models missing in backend/models/. "
                "Please ensure face_detection_yunet_2023mar.onnx and face_recognition_sface_2021dec.onnx exist."
            )
        _YUNET = cv2.FaceDetectorYN.create(
            str(YUNET_MODEL_PATH),
            "",
            (320, 320),
            score_threshold=0.50,
            nms_threshold=0.3,
            top_k=30,
        )
        _SFACE = cv2.FaceRecognizerSF.create(str(SFACE_MODEL_PATH), "")
    return _YUNET, _SFACE


def _enhance_clahe(frame: np.ndarray) -> np.ndarray:
    """Boost local contrast in dim webcam lighting before face detection."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l_ch)
    return cv2.cvtColor(cv2.merge((enhanced, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


def _detect_faces(image_bgr: np.ndarray) -> np.ndarray:
    """Detect faces on an image safely under lock (with low-light CLAHE retry)."""
    h, w = image_bgr.shape[:2]
    if h < 20 or w < 20:
        return np.empty((0, 15), dtype=np.float32)
    with _FACE_LOCK:
        detector, _ = _get_face_models()
        detector.setInputSize((w, h))
        _, faces = detector.detect(image_bgr)
        if faces is None or len(faces) == 0:
            _, faces = detector.detect(_enhance_clahe(image_bgr))
    if faces is None:
        return np.empty((0, 15), dtype=np.float32)
    return faces


def _is_good_face_quality(image_bgr: np.ndarray, face_row: np.ndarray, min_size: int = 26) -> bool:
    """Reject tiny or severely blurred faces before recognition (Section 10 Step 5)."""
    x, y, w, h = [int(v) for v in face_row[:4]]
    if w < min_size or h < min_size:
        return False
    ih, iw = image_bgr.shape[:2]
    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(iw, x + w)
    y1 = min(ih, y + h)
    crop = image_bgr[y0:y1, x0:x1]
    if crop.size == 0:
        return False
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return blur_var >= 8.0


def _extract_feature(image_bgr: np.ndarray, face_row: np.ndarray) -> np.ndarray:
    """Align face and compute 128-D SFace embedding in memory."""
    with _FACE_LOCK:
        _, recognizer = _get_face_models()
        aligned = recognizer.alignCrop(image_bgr, face_row)
        feat = recognizer.feature(aligned)
    return feat.flatten().astype(np.float32)


def extract_best_face_embedding(image_bgr: np.ndarray) -> Optional[np.ndarray]:
    """Extract a 128-D SFace embedding from the clearest face in an enrolment photo."""
    faces = _detect_faces(image_bgr)
    if len(faces) == 0:
        return None
    # Pick largest face area * confidence
    best_face = max(faces, key=lambda f: float(f[2] * f[3] * f[-1]))
    if float(best_face[2]) < 24 or float(best_face[3]) < 24:
        return None
    return _extract_feature(image_bgr, best_face)


def estimate_face_pose(image_bgr: np.ndarray, face_row: np.ndarray) -> Dict[str, Any]:
    """Estimate head pose ('center', 'left', 'right', 'up', 'down', 'adjust') from YuNet 5 landmarks."""
    ih, iw = image_bgr.shape[:2]
    fx, fy, fw, fh = [float(v) for v in face_row[:4]]
    rx, ry = float(face_row[4]), float(face_row[5])
    lx, ly = float(face_row[6]), float(face_row[7])
    nx, ny = float(face_row[8]), float(face_row[9])
    mrx, mry = float(face_row[10]), float(face_row[11])
    mlx, mly = float(face_row[12]), float(face_row[13])

    eye_dist = max(math.hypot(lx - rx, ly - ry), 1.0)
    eye_mid_x = (rx + lx) / 2.0
    eye_mid_y = (ry + ly) / 2.0
    mouth_mid_y = (mry + mly) / 2.0
    vert_span = max(mouth_mid_y - eye_mid_y, 1.0)

    yaw = (nx - eye_mid_x) / eye_dist
    pitch = (ny - eye_mid_y) / vert_span

    fcx = fx + fw / 2.0
    fcy = fy + fh / 2.0
    in_oval = (
        abs(fcx - iw / 2.0) <= iw * 0.25
        and abs(fcy - ih / 2.0) <= ih * 0.26
        and fh >= ih * 0.16
        and fh <= ih * 0.85
    )

    if not in_oval:
        pose = "position"
    elif yaw <= -0.13:
        pose = "left"
    elif yaw >= 0.13:
        pose = "right"
    elif pitch <= 0.41:
        pose = "up"
    elif pitch >= 0.63:
        pose = "down"
    else:
        pose = "center"

    return {
        "pose": pose,
        "yaw": round(yaw, 3),
        "pitch": round(pitch, 3),
        "in_oval": in_oval,
        "score": round(float(face_row[-1]), 3),
        "bbox": (int(fx), int(fy), int(fw), int(fh)),
    }


def extract_face_embedding_with_pose(
    image_bgr: np.ndarray,
) -> Tuple[Optional[np.ndarray], Optional[Dict[str, Any]]]:
    """Extract SFace 128-D embedding along with YuNet landmark pose metadata."""
    faces = _detect_faces(image_bgr)
    if len(faces) == 0:
        return None, None
    best_face = max(faces, key=lambda f: float(f[2] * f[3] * f[-1]))
    if float(best_face[2]) < 24 or float(best_face[3]) < 24:
        return None, None
    if not _is_good_face_quality(image_bgr, best_face, min_size=24):
        return None, None
    vec = _extract_feature(image_bgr, best_face)
    pose_info = estimate_face_pose(image_bgr, best_face)
    return vec, pose_info


def match_face_embedding(
    feature: np.ndarray,
    enrolled_persons: List[Dict[str, Any]],
    reg_threshold: float = 0.38,
    low_threshold: float = 0.28,
) -> Tuple[str, Optional[str], Optional[str], float]:
    """Compare face embedding against enrolled persons into 3 Phase 1 outcomes.

    Returns (outcome, person_id, full_name, cosine_score).
    Unmatched embeddings are never persisted.
    """
    if not enrolled_persons:
        return ("Unknown or Unregistered", None, None, 0.0)

    best_score = -1.0
    best_person: Optional[Dict[str, Any]] = None

    with _FACE_LOCK:
        _, recognizer = _get_face_models()
        feat_2d = feature.reshape(1, -1).astype(np.float32)
        for person in enrolled_persons:
            for ref_vec in person["embeddings"]:
                ref_2d = ref_vec.reshape(1, -1).astype(np.float32)
                score = float(recognizer.match(feat_2d, ref_2d, cv2.FaceRecognizerSF_FR_COSINE))
                if score > best_score:
                    best_score = score
                    best_person = person

    if best_person is None:
        return ("Unknown or Unregistered", None, None, 0.0)

    if best_score >= reg_threshold:
        return ("Registered", best_person["person_id"], best_person["full_name"], best_score)
    if best_score >= low_threshold:
        return ("Low-Confidence Review", best_person["person_id"], best_person["full_name"], best_score)
    return ("Unknown or Unregistered", None, None, max(0.0, best_score))


def is_duplicate_face(
    feature: np.ndarray,
    seen_features: List[np.ndarray],
    sim_thresh: float = 0.36,
) -> bool:
    """Check in-memory whether an unknown/low-conf face already appeared in this session."""
    if not seen_features:
        return False
    with _FACE_LOCK:
        _, recognizer = _get_face_models()
        feat_2d = feature.reshape(1, -1).astype(np.float32)
        for prev in seen_features:
            prev_2d = prev.reshape(1, -1).astype(np.float32)
            score = float(recognizer.match(feat_2d, prev_2d, cv2.FaceRecognizerSF_FR_COSINE))
            if score >= sim_thresh:
                return True
    return False


def save_alert_snapshot(frame: np.ndarray) -> str:
    """Save short-retention frame snapshot for staff alert review."""
    ALERT_SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    fname = f"alert_{uuid.uuid4().hex[:12]}.jpg"
    cv2.imwrite(str(ALERT_SNAPSHOTS_DIR / fname), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return fname


def process_surveillance_frame(
    frame: np.ndarray,
    enrolled_persons: List[Dict[str, Any]],
    reg_threshold: float = 0.36,
    low_threshold: float = 0.26,
) -> Dict[str, Any]:
    """Run shared Phase 1 pipeline on one frame: YOLO person + full-frame YuNet face -> SFace match."""
    annotated = frame.copy()
    h, w = frame.shape[:2]
    yolo_boxes = detect_persons_yolo(frame, conf_thresh=0.28)
    person_boxes: List[Tuple[int, int, int, int]] = [
        (int(max(0, x1)), int(max(0, y1)), int(min(w, x2)), int(min(h, y2)))
        for x1, y1, x2, y2, _ in yolo_boxes
    ]

    registered_hits: List[Dict[str, Any]] = []
    low_conf_hits: List[Dict[str, Any]] = []
    unknown_hits: List[Dict[str, Any]] = []

    # Run YuNet once on the full frame so faces are never clipped by tight person crops
    full_faces = _detect_faces(frame)
    matched_person_indices = set()

    for face in full_faces:
        fx1 = max(0, int(face[0]))
        fy1 = max(0, int(face[1]))
        fx2 = min(w - 1, fx1 + int(face[2]))
        fy2 = min(h - 1, fy1 + int(face[3]))
        fcx = (fx1 + fx2) / 2.0
        fcy = (fy1 + fy2) / 2.0

        for idx, (px1, py1, px2, py2) in enumerate(person_boxes):
            if px1 <= fcx <= px2 and py1 <= fcy <= py2:
                matched_person_indices.add(idx)

        if not _is_good_face_quality(frame, face):
            cv2.rectangle(annotated, (fx1, fy1), (fx2, fy2), (160, 174, 192), 2)
            cv2.putText(
                annotated,
                "Face too small/blurred",
                (max(4, fx1), max(18, fy1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (160, 174, 192),
                1,
                cv2.LINE_AA,
            )
            continue

        feature = _extract_feature(frame, face)
        outcome, pid, pname, score = match_face_embedding(
            feature, enrolled_persons, reg_threshold=reg_threshold, low_threshold=low_threshold
        )

        if outcome == "Registered":
            color = (34, 197, 94)  # Green (BGR)
            label = f"{pname} ({pid}) {score:.2f}"
            registered_hits.append({"person_id": pid, "full_name": pname, "confidence": score})
        elif outcome == "Low-Confidence Review":
            color = (0, 165, 255)  # Amber/Orange (BGR)
            label = f"Low-Conf Review ({score:.2f})"
            low_conf_hits.append({"person_id": pid, "confidence": score, "feature": feature, "bbox": (fx1, fy1, fx2, fy2)})
        else:
            color = (38, 38, 220)  # Red (BGR)
            label = f"Unknown / Unregistered ({score:.2f})"
            unknown_hits.append({"confidence": score, "feature": feature, "bbox": (fx1, fy1, fx2, fy2)})

        cv2.rectangle(annotated, (fx1, fy1), (fx2, fy2), color, 2)
        cv2.putText(
            annotated,
            label,
            (max(4, fx1), max(18, fy1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            color,
            2,
            cv2.LINE_AA,
        )

    # Draw grey boxes for YOLO person detections whose face was not visible/clear
    for idx, (px1, py1, px2, py2) in enumerate(person_boxes):
        if idx in matched_person_indices:
            cv2.rectangle(annotated, (px1, py1), (px2, py2), (160, 174, 192), 1)
            continue
        cv2.rectangle(annotated, (px1, py1), (px2, py2), (160, 174, 192), 2)
        cv2.putText(
            annotated,
            "Person (face unclear)",
            (px1, max(16, py1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (160, 174, 192),
            1,
            cv2.LINE_AA,
        )

    return {
        "annotated_frame": annotated,
        "person_count": max(len(person_boxes), len(registered_hits) + len(low_conf_hits) + len(unknown_hits)),
        "yolo_boxes": yolo_boxes,
        "face_boxes": [(int(f[0]), int(f[1]), int(f[0] + f[2]), int(f[1] + f[3])) for f in full_faces],
        "registered_hits": registered_hits,
        "low_conf_hits": low_conf_hits,
        "unknown_hits": unknown_hits,
    }


def run_phase1_clip_analysis(
    connection,
    video_path: Path,
    camera_id: str,
    zone_code: str,
    session_name: str,
    min_hits: int = 2,
    reg_threshold: float = 0.38,
    low_threshold: float = 0.28,
    save_snapshots: bool = True,
    max_sampled_frames: int = 35,
) -> Dict[str, Any]:
    """Run Phase 1 pipeline offline on a recorded clip (Review 1 workflow)."""
    enrolled_persons = load_active_enrolled_embeddings(connection)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Unable to open video clip. Please upload a valid MP4/AVI/MOV/MKV clip.")

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        step = max(1, total_frames // max_sampled_frames) if total_frames > 0 else max(1, int(fps * 0.5))

        hit_tracker: Dict[str, List[float]] = defaultdict(list)
        unknown_frames = 0
        low_conf_frames = 0
        best_unknown_frame: Optional[np.ndarray] = None
        best_unknown_conf = 0.0
        best_low_frame: Optional[np.ndarray] = None
        best_low_conf = 0.0
        max_persons = 0
        frames_processed = 0
        frame_idx = 0

        while frames_processed < max_sampled_frames:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % step != 0:
                frame_idx += 1
                continue

            res = process_surveillance_frame(
                frame,
                enrolled_persons,
                reg_threshold=reg_threshold,
                low_threshold=low_threshold,
            )
            max_persons = max(max_persons, res["person_count"])

            for hit in res["registered_hits"]:
                hit_tracker[hit["person_id"]].append(hit["confidence"])

            if res["unknown_hits"]:
                unknown_frames += 1
                top_u = max(h["confidence"] for h in res["unknown_hits"])
                if best_unknown_frame is None or top_u >= best_unknown_conf:
                    best_unknown_frame = res["annotated_frame"]
                    best_unknown_conf = top_u

            if res["low_conf_hits"]:
                low_conf_frames += 1
                top_l = max(h["confidence"] for h in res["low_conf_hits"])
                if best_low_frame is None or top_l >= best_low_conf:
                    best_low_frame = res["annotated_frame"]
                    best_low_conf = top_l

            frames_processed += 1
            frame_idx += 1

        if frames_processed == 0:
            raise ValueError("Clip contained no readable frames.")

        # Apply attendance rule: minimum repeated recognitions
        marked_persons = []
        for pid, scores in hit_tracker.items():
            if len(scores) >= min_hits:
                max_conf = max(scores)
                record_rule_based_attendance(
                    connection,
                    person_id=pid,
                    session_name=session_name,
                    zone_code=zone_code,
                    camera_id=camera_id,
                    confidence=max_conf,
                    hit_count=len(scores),
                    actor="phase1-clip-pipeline",
                )
                marked_persons.append({"person_id": pid, "hits": len(scores), "max_conf": round(max_conf, 3)})

        alerts_created = []
        if unknown_frames > 0:
            snap = save_alert_snapshot(best_unknown_frame) if (save_snapshots and best_unknown_frame is not None) else None
            aid = create_surveillance_alert(
                connection,
                alert_type="Unknown or Unregistered",
                camera_id=camera_id,
                zone_code=zone_code,
                confidence=best_unknown_conf,
                snapshot_filename=snap,
                notes=f"Detected in {unknown_frames}/{frames_processed} sampled frames (clip mode).",
            )
            alerts_created.append({"alert_uid": aid, "type": "Unknown or Unregistered"})

        if low_conf_frames > 0 and unknown_frames == 0:
            snap = save_alert_snapshot(best_low_frame) if (save_snapshots and best_low_frame is not None) else None
            aid = create_surveillance_alert(
                connection,
                alert_type="Low-Confidence Review",
                camera_id=camera_id,
                zone_code=zone_code,
                confidence=best_low_conf,
                snapshot_filename=snap,
                notes=f"Low-confidence match in {low_conf_frames}/{frames_processed} sampled frames; needs human review.",
            )
            alerts_created.append({"alert_uid": aid, "type": "Low-Confidence Review"})

        return {
            "frames_processed": frames_processed,
            "max_persons": max_persons,
            "marked_persons": marked_persons,
            "alerts_created": alerts_created,
            "unknown_frames": unknown_frames,
            "low_conf_frames": low_conf_frames,
        }
    finally:
        cap.release()


def save_fest_snapshot(
    frame: np.ndarray,
    zone_label: str,
    classification: str,
    timestamp_str: str,
) -> str:
    """Save persistent snapshot stamped with classification, time, and location for multi-day review."""
    FEST_SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    snap_img = frame.copy()
    h, w = snap_img.shape[:2]
    cv2.rectangle(snap_img, (0, max(0, h - 32)), (w, h), (11, 37, 69), -1)
    footer = f"{classification} | {zone_label} | {timestamp_str}"
    cv2.putText(snap_img, footer[:78], (10, max(18, h - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    fname = f"fest_{uuid.uuid4().hex[:12]}.jpg"
    cv2.imwrite(str(FEST_SNAPSHOTS_DIR / fname), snap_img, [cv2.IMWRITE_JPEG_QUALITY, 86])
    return fname


def run_fest_clip_analysis(
    connection,
    video_path: Path,
    event_id: str,
    event_name: str,
    zone_code: str,
    zone_name: str,
    camera_source: str = "recorded_clip",
    recorded_at: str = "",
    min_hits: int = 2,
    reg_threshold: float = 0.38,
    low_threshold: float = 0.28,
    max_sampled_frames: int = 35,
) -> Dict[str, Any]:
    """Process an uploaded clip for Fest Registered vs Unregistered entry tracking."""
    enrolled, registered_ids = load_fest_registered_embeddings(connection, event_id=event_id)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Unable to open uploaded video clip.")

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        step = max(1, total_frames // max_sampled_frames) if total_frames > 0 else max(1, int(fps * 0.5))

        ts_base = recorded_at.replace("T", " ").strip() if recorded_at else datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if len(ts_base) == 16:
            ts_base += ":00"

        reg_hits: Dict[str, Dict[str, Any]] = {}
        non_fest_enrolled_hits: Dict[str, Dict[str, Any]] = {}
        unknown_best_frame: Optional[np.ndarray] = None
        unknown_best_conf = 0.0
        unknown_count = 0
        low_best_frame: Optional[np.ndarray] = None
        low_best_conf = 0.0
        low_best_candidate: Optional[str] = None
        low_count = 0
        frames_processed = 0
        frame_idx = 0

        while frames_processed < max_sampled_frames:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % step != 0:
                frame_idx += 1
                continue

            res = process_surveillance_frame(
                frame,
                enrolled,
                reg_threshold=reg_threshold,
                low_threshold=low_threshold,
            )

            for hit in res["registered_hits"]:
                pid = hit["person_id"]
                is_event_reg = (pid.strip().lower() in registered_ids)
                bucket = reg_hits if is_event_reg else non_fest_enrolled_hits
                if pid not in bucket:
                    bucket[pid] = {"name": hit["full_name"], "scores": [], "frame": res["annotated_frame"]}
                bucket[pid]["scores"].append(hit["confidence"])

            if res["unknown_hits"]:
                unknown_count += 1
                top_u = max(h["confidence"] for h in res["unknown_hits"])
                if unknown_best_frame is None or top_u >= unknown_best_conf:
                    unknown_best_frame = res["annotated_frame"]
                    unknown_best_conf = top_u

            if res["low_conf_hits"]:
                low_count += 1
                top_l_hit = max(res["low_conf_hits"], key=lambda h: h["confidence"])
                if low_best_frame is None or top_l_hit["confidence"] >= low_best_conf:
                    low_best_frame = res["annotated_frame"]
                    low_best_conf = top_l_hit["confidence"]
                    low_best_candidate = top_l_hit.get("person_id")

            frames_processed += 1
            frame_idx += 1

        if frames_processed == 0:
            raise ValueError("Uploaded clip contained no readable frames.")

        registered_logged = 0
        unregistered_logged = 0
        low_conf_logged = 0
        zone_label = f"{zone_name} ({zone_code})"

        for pid, info in reg_hits.items():
            if len(info["scores"]) >= min_hits:
                create_fest_entry_log(
                    connection,
                    event_id=event_id,
                    event_name=event_name,
                    zone_code=zone_code,
                    camera_source=camera_source,
                    classification="Registered",
                    confidence=max(info["scores"]),
                    person_id=pid,
                    student_name=info["name"],
                    prn=pid,
                    notes=f"Recognized across {len(info['scores'])} sampled frames.",
                    detected_at=ts_base,
                )
                registered_logged += 1

        for pid, info in non_fest_enrolled_hits.items():
            if len(info["scores"]) >= min_hits:
                snap = save_fest_snapshot(info["frame"], zone_label, "Unregistered (Not in Event)", ts_base)
                create_fest_entry_log(
                    connection,
                    event_id=event_id,
                    event_name=event_name,
                    zone_code=zone_code,
                    camera_source=camera_source,
                    classification="Unregistered",
                    confidence=max(info["scores"]),
                    person_id=pid,
                    student_name=info["name"],
                    prn=pid,
                    snapshot_filename=snap,
                    notes=f"Enrolled campus profile, NOT registered for {event_name} ({event_id}).",
                    detected_at=ts_base,
                )
                unregistered_logged += 1

        if unknown_count > 0 and unknown_best_frame is not None:
            snap = save_fest_snapshot(unknown_best_frame, zone_label, "Unregistered (Unknown)", ts_base)
            create_fest_entry_log(
                connection,
                event_id=event_id,
                event_name=event_name,
                zone_code=zone_code,
                camera_source=camera_source,
                classification="Unregistered",
                confidence=unknown_best_conf,
                snapshot_filename=snap,
                notes=f"Unknown/unregistered person detected in {unknown_count}/{frames_processed} sampled frames.",
                detected_at=ts_base,
            )
            unregistered_logged += 1

        if low_count > 0 and low_best_frame is not None and unknown_count == 0:
            snap = save_fest_snapshot(low_best_frame, zone_label, "Low-Confidence", ts_base)
            create_fest_entry_log(
                connection,
                event_id=event_id,
                event_name=event_name,
                zone_code=zone_code,
                camera_source=camera_source,
                classification="Low-Confidence",
                confidence=low_best_conf,
                person_id=low_best_candidate,
                snapshot_filename=snap,
                notes=f"Low-confidence match in {low_count}/{frames_processed} frames; needs admin verification.",
                detected_at=ts_base,
            )
            low_conf_logged += 1

        return {
            "frames_processed": frames_processed,
            "registered_logged": registered_logged,
            "unregistered_logged": unregistered_logged,
            "low_conf_logged": low_conf_logged,
        }
    finally:
        cap.release()
