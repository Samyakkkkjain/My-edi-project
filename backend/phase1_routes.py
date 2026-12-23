"""Flask routes for Phase 1 (FF No. 180): Consent Enrolment, Camera Registry,
Shared YOLO + Face Recognition Surveillance, Unknown Person Alerts, Attendance,
Audit Logs, and Section 15 Evaluation Metrics.
"""

import base64
import io
import os
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
from flask import (
    Blueprint,
    Response,
    abort,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    session,
    url_for,
)
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from werkzeug.utils import secure_filename

from face_pipeline import extract_best_face_embedding, run_phase1_clip_analysis
from live_camera import LIVE_CAMERA
from persona_enrolment import PERSONA_POSES, PERSONA_SESSION
from surveillance_db import (
    ALERT_SNAPSHOTS_DIR,
    CONSENT_NOTICE_VERSION,
    CONSENT_PURPOSE,
    NON_BIOMETRIC_ALT,
    ensure_phase1_schema,
    enroll_person_with_consent,
    log_audit,
    purge_expired_snapshots,
    withdraw_consent_and_delete_embeddings,
)
from zones_seed import CAMPUS_ZONES, ensure_crowd_schema_and_seed

phase1_bp = Blueprint("phase1_bp", __name__)

_GET_DB_FN = None
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


def configure_phase1_module(app, get_db_connection_fn) -> None:
    """Initialize Phase 1 tables and register phase1_bp."""
    global _GET_DB_FN
    _GET_DB_FN = get_db_connection_fn
    LIVE_CAMERA.set_db_provider(_GET_DB_FN)

    conn = _GET_DB_FN()
    try:
        ensure_crowd_schema_and_seed(conn)
        ensure_phase1_schema(conn)
    finally:
        conn.close()

    if "phase1_bp" not in app.blueprints:
        app.register_blueprint(phase1_bp)


def _require_admin():
    if not session.get("admin_logged_in"):
        return redirect(url_for("admin_login"))
    return None


@phase1_bp.route("/admin-phase1")
def phase1_dashboard():
    auth = _require_admin()
    if auth is not None:
        return auth

    conn = _GET_DB_FN()
    try:
        ensure_crowd_schema_and_seed(conn)
        ensure_phase1_schema(conn)

        zones = [dict(r) for r in conn.execute("SELECT zone_code, zone_name, parent_zone FROM crowd_zones WHERE is_active = 1 ORDER BY id").fetchall()]
        cameras = [dict(r) for r in conn.execute("SELECT * FROM surveillance_cameras ORDER BY camera_id").fetchall()]
        enrolled_count = conn.execute(
            """
            SELECT COUNT(DISTINCT p.person_id)
            FROM surveillance_persons p
            INNER JOIN person_consents c ON p.person_id = c.person_id
            WHERE p.status = 'Active' AND c.consent_given = 1 AND c.withdrawn_at IS NULL
            """
        ).fetchone()[0]
        alerts = [
            dict(r)
            for r in conn.execute(
                """
                SELECT a.*, COALESCE(z.zone_name, a.zone_code) AS zone_name
                FROM surveillance_alerts a
                LEFT JOIN crowd_zones z ON a.zone_code = z.zone_code
                ORDER BY a.id DESC
                LIMIT 30
                """
            ).fetchall()
        ]
        pending_alerts = sum(1 for a in alerts if a["status"] == "Pending Review")
        attendance_rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT att.*, COALESCE(p.full_name, att.person_id) AS full_name,
                       COALESCE(z.zone_name, att.zone_code) AS zone_name
                FROM surveillance_attendance att
                LEFT JOIN surveillance_persons p ON att.person_id = p.person_id
                LEFT JOIN crowd_zones z ON att.zone_code = z.zone_code
                ORDER BY att.id DESC
                LIMIT 40
                """
            ).fetchall()
        ]
        audit_logs = [
            dict(r)
            for r in conn.execute("SELECT * FROM surveillance_audit_logs ORDER BY id DESC LIMIT 30").fetchall()
        ]
        eval_runs = [
            dict(r)
            for r in conn.execute("SELECT * FROM evaluation_runs ORDER BY id DESC LIMIT 20").fetchall()
        ]
    finally:
        conn.close()

    return render_template(
        "phase1_surveillance.html",
        zones=zones,
        cameras=cameras,
        enrolled_count=enrolled_count,
        alerts=alerts,
        pending_alerts=pending_alerts,
        attendance_rows=attendance_rows,
        audit_logs=audit_logs,
        eval_runs=eval_runs,
        live_status=LIVE_CAMERA.get_status(),
        today_str=datetime.now().strftime("%Y-%m-%d"),
        message=request.args.get("msg", "").strip(),
        error=request.args.get("err", "").strip(),
    )


@phase1_bp.route("/admin-phase1/enrolment", methods=["GET", "POST"])
def phase1_enrolment():
    auth = _require_admin()
    if auth is not None:
        return auth

    conn = _GET_DB_FN()
    try:
        ensure_phase1_schema(conn)

        if request.method == "POST":
            person_id = request.form.get("person_id", "").strip()
            full_name = request.form.get("full_name", "").strip()
            role = request.form.get("role", "Volunteer").strip() or "Volunteer"
            is_adult = request.form.get("is_adult_confirmed")
            consent_ok = request.form.get("consent_given")
            photos = request.files.getlist("photos")
            webcam_data_url = request.form.get("webcam_snapshot", "").strip()

            if not person_id or not full_name:
                return redirect(url_for("phase1_bp.phase1_enrolment", err="Person ID and Full Name are required."))
            if not is_adult or not consent_ok:
                return redirect(
                    url_for(
                        "phase1_bp.phase1_enrolment",
                        err="Informed written consent and adult volunteer confirmation (18+) are mandatory per Section 20.",
                    )
                )

            extracted: List[Any] = []
            # 1. Process 5 Persona multi-angle upload slots (Center, Left, Right, Up, Down)
            persona_slots_uploaded = 0
            for pose_key, pose_title, _ in PERSONA_POSES:
                slot_file = request.files.get(f"photo_{pose_key}")
                if not slot_file or not slot_file.filename:
                    continue
                raw = np.frombuffer(slot_file.read(), dtype=np.uint8)
                img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
                if img is None:
                    continue
                vec = extract_best_face_embedding(img)
                if vec is None:
                    return redirect(
                        url_for(
                            "phase1_bp.phase1_enrolment",
                            err=f"No clear face detected in '{pose_title}' photo. Please upload a clear well-lit photo.",
                        )
                    )
                extracted.append((f"persona_{pose_key}", vec))
                persona_slots_uploaded += 1

            # 2. Process general multi-photo uploads (backward compatible)
            for photo in photos:
                if not photo or not photo.filename:
                    continue
                raw = np.frombuffer(photo.read(), dtype=np.uint8)
                img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
                if img is None:
                    continue
                vec = extract_best_face_embedding(img)
                if vec is not None:
                    extracted.append((secure_filename(photo.filename) or "upload.jpg", vec))

            # 3. Optional base64 snapshot (legacy compatibility)
            if webcam_data_url and "," in webcam_data_url:
                try:
                    b64_part = webcam_data_url.split(",", 1)[1]
                    raw = np.frombuffer(base64.b64decode(b64_part), dtype=np.uint8)
                    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
                    if img is not None:
                        vec = extract_best_face_embedding(img)
                        if vec is not None:
                            extracted.append(("webcam_capture.jpg", vec))
                except Exception:
                    pass

            if not extracted:
                return redirect(
                    url_for(
                        "phase1_bp.phase1_enrolment",
                        err="No clear face detected in the provided photo(s). Please capture all 5 Persona angles or upload clear photos.",
                    )
                )

            enroll_person_with_consent(
                conn,
                person_id=person_id,
                full_name=full_name,
                role=role,
                embeddings=extracted,
                actor="admin",
                replace_existing=(persona_slots_uploaded >= 5),
            )
            return redirect(
                url_for(
                    "phase1_bp.phase1_enrolment",
                    msg=f"Enrolled {full_name} ({person_id}) with {len(extracted)} encrypted face embedding(s) and consent record.",
                )
            )

        persons = [
            dict(r)
            for r in conn.execute(
                """
                SELECT
                    p.*,
                    (SELECT COUNT(*) FROM face_embeddings e WHERE e.person_id = p.person_id) AS sample_count,
                    c.notice_version,
                    c.given_at,
                    c.withdrawn_at,
                    c.consent_given
                FROM surveillance_persons p
                LEFT JOIN person_consents c
                    ON c.id = (
                        SELECT id FROM person_consents c2
                        WHERE c2.person_id = p.person_id
                        ORDER BY c2.id DESC LIMIT 1
                    )
                ORDER BY p.id DESC
                """
            ).fetchall()
        ]
    finally:
        conn.close()

    return render_template(
        "phase1_enrolment.html",
        persons=persons,
        persona_status=PERSONA_SESSION.get_status(),
        persona_poses=PERSONA_POSES,
        consent_purpose=CONSENT_PURPOSE,
        notice_version=CONSENT_NOTICE_VERSION,
        non_biometric_alt=NON_BIOMETRIC_ALT,
        message=request.args.get("msg", "").strip(),
        error=request.args.get("err", "").strip(),
    )


@phase1_bp.route("/admin-phase1/enrolment/persona/start", methods=["POST"])
def persona_start():
    auth = _require_admin()
    if auth is not None:
        return auth

    person_id = request.form.get("person_id", "").strip()
    full_name = request.form.get("full_name", "").strip()
    role = request.form.get("role", "Student").strip() or "Student"
    camera_source = request.form.get("camera_source", "0").strip() or "0"
    is_adult = request.form.get("is_adult_confirmed")
    consent_ok = request.form.get("consent_given")

    if not person_id or not full_name:
        return redirect(url_for("phase1_bp.phase1_enrolment", err="Person ID / PRN and Full Name are required for Persona verification."))
    if not is_adult or not consent_ok:
        return redirect(
            url_for(
                "phase1_bp.phase1_enrolment",
                err="Informed written consent and adult confirmation (18+) are mandatory before biometric capture.",
            )
        )

    ok, msg = PERSONA_SESSION.start_session(
        person_id=person_id,
        full_name=full_name,
        role=role,
        camera_source=camera_source,
    )
    return redirect(url_for("phase1_bp.phase1_enrolment", msg=msg if ok else "", err="" if ok else msg))


@phase1_bp.route("/admin-phase1/enrolment/persona/feed")
def persona_live_feed():
    auth = _require_admin()
    if auth is not None:
        return auth
    return Response(
        PERSONA_SESSION.mjpeg_generator(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@phase1_bp.route("/admin-phase1/enrolment/persona/capture-step", methods=["POST"])
def persona_capture_step():
    auth = _require_admin()
    if auth is not None:
        return auth
    ok, msg = PERSONA_SESSION.capture_current_step()
    return redirect(url_for("phase1_bp.phase1_enrolment", msg=msg if ok else "", err="" if ok else msg))


@phase1_bp.route("/admin-phase1/enrolment/persona/complete", methods=["POST"])
def persona_complete():
    auth = _require_admin()
    if auth is not None:
        return auth

    conn = _GET_DB_FN()
    try:
        ensure_phase1_schema(conn)
        ok, msg, _ = PERSONA_SESSION.complete_and_save(conn, actor="admin")
    finally:
        conn.close()
    return redirect(url_for("phase1_bp.phase1_enrolment", msg=msg if ok else "", err="" if ok else msg))


@phase1_bp.route("/admin-phase1/enrolment/persona/stop", methods=["POST"])
def persona_stop():
    auth = _require_admin()
    if auth is not None:
        return auth
    PERSONA_SESSION.stop_session()
    return redirect(url_for("phase1_bp.phase1_enrolment", msg="Persona camera stopped."))


@phase1_bp.route("/admin-phase1/withdraw/<person_id>", methods=["POST"])
def withdraw_person_consent(person_id: str):
    auth = _require_admin()
    if auth is not None:
        return auth

    conn = _GET_DB_FN()
    try:
        deleted = withdraw_consent_and_delete_embeddings(conn, person_id, actor="admin")
    finally:
        conn.close()

    return redirect(
        url_for(
            "phase1_bp.phase1_enrolment",
            msg=f"Consent withdrawn for {person_id}. Deleted {deleted} encrypted embedding(s); audit record retained.",
        )
    )


@phase1_bp.route("/admin-phase1/cameras", methods=["POST"])
def add_or_update_camera():
    auth = _require_admin()
    if auth is not None:
        return auth

    camera_id = request.form.get("camera_id", "").strip().upper()
    zone_code = request.form.get("zone_code", "").strip()
    source_type = request.form.get("source_type", "webcam").strip()
    source_uri = request.form.get("source_uri", "0").strip() or "0"
    if not camera_id or not zone_code:
        return redirect(url_for("phase1_bp.phase1_dashboard", err="Camera ID and Zone are required."))

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn = _GET_DB_FN()
    try:
        conn.execute(
            """
            INSERT INTO surveillance_cameras (camera_id, zone_code, source_type, source_uri, status, created_at)
            VALUES (?, ?, ?, ?, 'Active', ?)
            ON CONFLICT(camera_id) DO UPDATE SET
                zone_code = excluded.zone_code,
                source_type = excluded.source_type,
                source_uri = excluded.source_uri,
                status = 'Active'
            """,
            (camera_id, zone_code, source_type, source_uri, now),
        )
        log_audit(conn, "admin", "CAMERA_UPSERT", camera_id, f"Zone {zone_code}, {source_type}: {source_uri}")
        conn.commit()
    finally:
        conn.close()

    return redirect(url_for("phase1_bp.phase1_dashboard", msg=f"Saved camera {camera_id} mapped to {zone_code}."))


@phase1_bp.route("/admin-phase1/analyse-clip", methods=["POST"])
def analyse_recorded_clip():
    auth = _require_admin()
    if auth is not None:
        return auth

    upload = request.files.get("clip")
    camera_id = request.form.get("camera_id", "CAM-02").strip() or "CAM-02"
    zone_code = request.form.get("zone_code", "B1-F1").strip() or "B1-F1"
    session_name = request.form.get("session_name", "Review-1 Session").strip() or "Review-1 Session"
    min_hits = max(1, int(request.form.get("min_hits", 2) or 2))
    reg_thresh = float(request.form.get("reg_threshold", 0.38) or 0.38)
    low_thresh = float(request.form.get("low_threshold", 0.28) or 0.28)
    save_snapshots = bool(request.form.get("save_snapshots"))

    if not upload or not upload.filename:
        return redirect(url_for("phase1_bp.phase1_dashboard", err="Please select a recorded video clip."))

    safe_name = secure_filename(upload.filename) or "clip.mp4"
    ext = Path(safe_name).suffix.lower() or ".mp4"
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        return redirect(url_for("phase1_bp.phase1_dashboard", err=f"Unsupported clip format: {ext}"))

    tmp_path = None
    conn = _GET_DB_FN()
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp_path = Path(tmp.name)
        upload.save(str(tmp_path))

        result = run_phase1_clip_analysis(
            conn,
            video_path=tmp_path,
            camera_id=camera_id,
            zone_code=zone_code,
            session_name=session_name,
            min_hits=min_hits,
            reg_threshold=reg_thresh,
            low_threshold=low_thresh,
            save_snapshots=save_snapshots,
        )
        log_audit(
            conn,
            "admin",
            "PHASE1_CLIP_ANALYSED",
            f"{camera_id}@{zone_code}",
            f"Clip {safe_name} (deleted after processing): {result['frames_processed']} frames, "
            f"{len(result['marked_persons'])} attendance, {len(result['alerts_created'])} alerts.",
        )
        conn.commit()
    except Exception as exc:
        return redirect(url_for("phase1_bp.phase1_dashboard", err=f"Clip analysis failed: {exc}"))
    finally:
        conn.close()
        if tmp_path is not None and tmp_path.exists():
            try:
                os.remove(tmp_path)
            except OSError:
                pass

    return redirect(
        url_for(
            "phase1_bp.phase1_dashboard",
            msg=(
                f"Processed {safe_name} ({result['frames_processed']} frames; clip deleted). "
                f"Attendance marked: {len(result['marked_persons'])}, Alerts raised: {len(result['alerts_created'])}."
            ),
        )
    )


@phase1_bp.route("/admin-phase1/live/start", methods=["POST"])
def start_phase1_live():
    auth = _require_admin()
    if auth is not None:
        return auth

    source = request.form.get("camera_source", "0").strip() or "0"
    camera_id = request.form.get("camera_id", "CAM-01").strip() or "CAM-01"
    zone_code = request.form.get("zone_code", "G01").strip() or "G01"
    session_name = request.form.get("session_name", "Live Phase 1 Session").strip() or "Live Phase 1 Session"
    min_hits = max(1, int(request.form.get("min_hits", 2) or 2))
    reg_thresh = float(request.form.get("reg_threshold", 0.38) or 0.38)
    low_thresh = float(request.form.get("low_threshold", 0.28) or 0.28)
    save_snapshots = bool(request.form.get("save_snapshots"))

    ok, msg = LIVE_CAMERA.start_phase1_session(
        source_str=source,
        camera_id=camera_id,
        zone_code=zone_code,
        session_name=session_name,
        min_hits=min_hits,
        reg_threshold=reg_thresh,
        low_threshold=low_thresh,
        save_snapshots=save_snapshots,
    )
    if ok:
        conn = _GET_DB_FN()
        try:
            log_audit(conn, "admin", "PHASE1_LIVE_START", f"{camera_id}@{zone_code}", f"Source: {source}")
            conn.commit()
        finally:
            conn.close()
        return redirect(url_for("phase1_bp.phase1_dashboard", msg=msg))
    return redirect(url_for("phase1_bp.phase1_dashboard", err=msg))


@phase1_bp.route("/admin-phase1/live/stop", methods=["POST"])
def stop_phase1_live():
    auth = _require_admin()
    if auth is not None:
        return auth

    saved = LIVE_CAMERA.stop_session(save_crowd=True)
    if saved:
        return redirect(
            url_for(
                "phase1_bp.phase1_dashboard",
                msg=(
                    f"Live camera stopped & saved high-quality heatmap: {saved['people_detected']} unique people "
                    f"(Peak {saved['max_crowd_count']}, {saved['crowd_level']})."
                ),
            )
        )
    return redirect(url_for("phase1_bp.phase1_dashboard", msg="Live surveillance camera stopped."))


@phase1_bp.route("/admin-phase1/live/status")
def phase1_live_status():
    if not session.get("admin_logged_in"):
        return jsonify({"error": "unauthorized"}), 401
    return jsonify(LIVE_CAMERA.get_status())


@phase1_bp.route("/admin-phase1/live/feed")
def phase1_live_feed():
    auth = _require_admin()
    if auth is not None:
        return auth

    def generate():
        while True:
            frame_bytes = LIVE_CAMERA.get_latest_jpeg()
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
            if not LIVE_CAMERA.is_running():
                break
            time.sleep(0.30)

    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")


@phase1_bp.route("/admin-phase1/alerts/<int:alert_id>/review", methods=["POST"])
def review_alert(alert_id: int):
    auth = _require_admin()
    if auth is not None:
        return auth

    decision = request.form.get("decision", "Reviewed - Dismissed").strip()
    note = request.form.get("notes", "").strip()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    conn = _GET_DB_FN()
    try:
        conn.execute(
            """
            UPDATE surveillance_alerts
            SET status = ?, reviewed_by = 'admin', reviewed_at = ?,
                notes = CASE WHEN ? != '' THEN ? ELSE notes END
            WHERE id = ?
            """,
            (decision, now, note, note, alert_id),
        )
        log_audit(conn, "admin", "ALERT_REVIEWED", f"alert#{alert_id}", f"{decision} {note}".strip())
        conn.commit()
    finally:
        conn.close()

    return redirect(url_for("phase1_bp.phase1_dashboard", msg=f"Alert #{alert_id} updated to '{decision}'."))


@phase1_bp.route("/admin-phase1/alerts/snapshot/<filename>")
def serve_alert_snapshot(filename: str):
    auth = _require_admin()
    if auth is not None:
        return auth
    safe = secure_filename(filename)
    if not safe or not (ALERT_SNAPSHOTS_DIR / safe).exists():
        abort(404)
    return send_from_directory(str(ALERT_SNAPSHOTS_DIR), safe)


@phase1_bp.route("/admin-phase1/alerts/purge-expired", methods=["POST"])
def purge_expired_alerts():
    auth = _require_admin()
    if auth is not None:
        return auth
    conn = _GET_DB_FN()
    try:
        removed = purge_expired_snapshots(conn)
    finally:
        conn.close()
    return redirect(url_for("phase1_bp.phase1_dashboard", msg=f"Purged {removed} expired alert snapshot(s)."))


@phase1_bp.route("/admin-phase1/attendance/correct", methods=["POST"])
def correct_attendance():
    auth = _require_admin()
    if auth is not None:
        return auth

    att_id = request.form.get("attendance_id", "").strip()
    new_status = request.form.get("status", "Present").strip()
    reason = request.form.get("reason", "Manual staff correction").strip()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    conn = _GET_DB_FN()
    try:
        conn.execute(
            """
            UPDATE surveillance_attendance
            SET status = ?, is_manual_correction = 1, updated_at = ?
            WHERE id = ?
            """,
            (new_status, now, att_id),
        )
        log_audit(conn, "admin", "MANUAL_ATTENDANCE_CORRECTION", f"attendance#{att_id}", f"Set to {new_status}: {reason}")
        conn.commit()
    finally:
        conn.close()

    return redirect(url_for("phase1_bp.phase1_dashboard", msg=f"Attendance record #{att_id} updated to {new_status} (logged)."))


@phase1_bp.route("/admin-phase1/evaluation", methods=["POST"])
def save_evaluation_run():
    auth = _require_admin()
    if auth is not None:
        return auth

    scenario_name = request.form.get("scenario_name", "Pilot Scenario").strip() or "Pilot Scenario"
    lighting = request.form.get("lighting", "Normal").strip()
    camera_angle = request.form.get("camera_angle", "Front").strip()
    distance = request.form.get("distance", "Near (1.5-3m)").strip()
    reg_thresh = float(request.form.get("reg_threshold", 0.38) or 0.38)
    low_thresh = float(request.form.get("low_threshold", 0.28) or 0.28)
    tp = max(0, int(request.form.get("tp", 0) or 0))
    fp = max(0, int(request.form.get("fp", 0) or 0))
    tn = max(0, int(request.form.get("tn", 0) or 0))
    fn = max(0, int(request.form.get("fn", 0) or 0))
    att_ok = max(0, int(request.form.get("attendance_correct", 0) or 0))
    att_total = max(0, int(request.form.get("attendance_total", 0) or 0))
    notes = request.form.get("notes", "").strip()

    precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fmr = (fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnmr = (fn / (fn + tp)) if (fn + tp) > 0 else 0.0
    att_acc = (att_ok / att_total) if att_total > 0 else 0.0
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    conn = _GET_DB_FN()
    try:
        conn.execute(
            """
            INSERT INTO evaluation_runs (
                scenario_name, lighting, camera_angle, distance,
                reg_threshold, low_threshold, tp, fp, tn, fn,
                fmr, fnmr, precision_score, recall_score, f1_score,
                attendance_correct, attendance_total, attendance_accuracy,
                notes, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                scenario_name, lighting, camera_angle, distance,
                reg_thresh, low_thresh, tp, fp, tn, fn,
                round(fmr, 4), round(fnmr, 4), round(precision, 4), round(recall, 4), round(f1, 4),
                att_ok, att_total, round(att_acc, 4),
                notes, now,
            ),
        )
        log_audit(conn, "admin", "EVALUATION_SAVED", scenario_name, f"F1={f1:.2%}, FMR={fmr:.2%}, FNMR={fnmr:.2%}")
        conn.commit()
    finally:
        conn.close()

    return redirect(url_for("phase1_bp.phase1_dashboard", msg=f"Saved evaluation '{scenario_name}' (F1: {f1*100:.1f}%, Attendance Acc: {att_acc*100:.1f}%)."))


@phase1_bp.route("/admin-phase1/attendance/export/pdf")
def export_phase1_pdf():
    auth = _require_admin()
    if auth is not None:
        return auth

    conn = _GET_DB_FN()
    try:
        att_rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT a.*, COALESCE(p.full_name, a.person_id) AS full_name
                FROM surveillance_attendance a
                LEFT JOIN surveillance_persons p ON a.person_id = p.person_id
                ORDER BY a.id DESC
                """
            ).fetchall()
        ]
        alerts = [dict(r) for r in conn.execute("SELECT * FROM surveillance_alerts ORDER BY id DESC LIMIT 25").fetchall()]
    finally:
        conn.close()

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=36, rightMargin=36, topMargin=38, bottomMargin=38)
    base = getSampleStyleSheet()
    navy = colors.HexColor("#0b2545")
    border = colors.HexColor("#cbd5e1")
    light_bg = colors.HexColor("#f1f5f9")
    h2 = ParagraphStyle("P1H2", parent=base["Heading2"], fontSize=12, textColor=colors.HexColor("#1d4e89"), spaceBefore=10, spaceAfter=6)
    body = ParagraphStyle("P1Body", parent=base["Normal"], fontSize=9, leading=13)

    story: List[Any] = [
        Paragraph("VIT Phase 1 AI Surveillance & Attendance Report (FF No. 180)", ParagraphStyle("P1T", parent=base["Title"], fontSize=16, textColor=navy, alignment=0)),
        Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')} | Privacy Rule: Unmatched faces processed in memory only; consent enforced.", body),
        Spacer(1, 8),
        Paragraph("1. Automated & Corrected Attendance Log", h2),
    ]

    if att_rows:
        data = [["Person ID", "Name", "Session", "Date", "Zone", "Hits", "Conf", "Status"]] + [
            [r["person_id"], r["full_name"], r["session_name"], r["attendance_date"], r["zone_code"], str(r["recognition_count"]), f"{r['max_confidence']:.2f}", r["status"]]
            for r in att_rows
        ]
        tbl = Table(data, colWidths=[0.75 * inch, 1.15 * inch, 1.1 * inch, 0.8 * inch, 0.65 * inch, 0.45 * inch, 0.55 * inch, 0.8 * inch], repeatRows=1)
        tbl.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), navy), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTSIZE", (0, 0), (-1, -1), 8), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, light_bg]), ("GRID", (0, 0), (-1, -1), 0.5, border)]))
        story.append(tbl)
    else:
        story.append(Paragraph("No attendance records logged yet.", body))

    story.append(Paragraph("2. Unknown / Low-Confidence Alerts (Human Review Log)", h2))
    if alerts:
        adata = [["Alert ID", "Type", "Camera", "Zone", "Timestamp", "Conf", "Status"]] + [
            [a["alert_uid"], a["alert_type"], a["camera_id"], a["zone_code"], a["timestamp"], f"{a['confidence']:.2f}", a["status"]]
            for a in alerts
        ]
        atbl = Table(adata, colWidths=[0.8 * inch, 1.35 * inch, 0.7 * inch, 0.65 * inch, 1.15 * inch, 0.5 * inch, 1.1 * inch], repeatRows=1)
        atbl.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), navy), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTSIZE", (0, 0), (-1, -1), 8), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, light_bg]), ("GRID", (0, 0), (-1, -1), 0.5, border)]))
        story.append(atbl)
    else:
        story.append(Paragraph("No alerts recorded.", body))

    doc.build(story)
    return Response(
        buf.getvalue(),
        mimetype="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="phase1_surveillance_report.pdf"'},
    )
