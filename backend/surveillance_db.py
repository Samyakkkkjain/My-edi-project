"""Database schema, encrypted face-embedding storage, consent, alerts, attendance, and audit logs for Phase 1."""

import json
import os
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from cryptography.fernet import Fernet

MODELS_DIR = Path(__file__).resolve().parent / "models"
KEY_FILE = MODELS_DIR / ".embedding.key"
ALERT_SNAPSHOTS_DIR = Path(__file__).resolve().parent / "crowd_artifacts" / "alert_snapshots"
FEST_SNAPSHOTS_DIR = Path(__file__).resolve().parent / "crowd_artifacts" / "fest_snapshots"

CONSENT_NOTICE_VERSION = "v1.0-2026"
CONSENT_PURPOSE = "Phase 1 AI Security Alerts & Automated Attendance (Adult Volunteers Only)"
NON_BIOMETRIC_ALT = "Existing QR Ticket / Manual Register Attendance"
DEFAULT_RETENTION_DAYS = 30

_FERNET: Optional[Fernet] = None


def _get_fernet() -> Fernet:
    """Load or generate a symmetric Fernet key for encrypting stored face embeddings."""
    global _FERNET
    if _FERNET is not None:
        return _FERNET

    env_key = os.getenv("EMBEDDING_KEY", "").strip()
    if env_key:
        _FERNET = Fernet(env_key.encode("utf-8"))
        return _FERNET

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if KEY_FILE.exists():
        key_bytes = KEY_FILE.read_bytes().strip()
    else:
        key_bytes = Fernet.generate_key()
        KEY_FILE.write_bytes(key_bytes)
    _FERNET = Fernet(key_bytes)
    return _FERNET


def encrypt_embedding(vec: np.ndarray) -> str:
    """Encrypt a 128-D float32 face embedding vector as a Fernet token string."""
    payload = json.dumps(vec.astype(float).tolist()).encode("utf-8")
    return _get_fernet().encrypt(payload).decode("utf-8")


def decrypt_embedding(token: str) -> np.ndarray:
    """Decrypt a Fernet token string back into a float32 numpy vector."""
    raw = _get_fernet().decrypt(token.encode("utf-8"))
    arr = json.loads(raw.decode("utf-8"))
    return np.array(arr, dtype=np.float32)


def ensure_phase1_schema(connection) -> None:
    """Create all Phase 1 tables and seed initial camera definitions."""
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS surveillance_persons (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_id TEXT UNIQUE NOT NULL,
            full_name TEXT NOT NULL,
            role TEXT DEFAULT 'Volunteer',
            status TEXT DEFAULT 'Active',
            created_at TEXT NOT NULL
        )
        """
    )

    # Face embeddings stored in a separate table linked only by person_id (Section 8 & 20)
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS face_embeddings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_id TEXT NOT NULL,
            embedding_enc TEXT NOT NULL,
            sample_label TEXT,
            created_at TEXT NOT NULL
        )
        """
    )

    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS person_consents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_id TEXT NOT NULL,
            purpose TEXT NOT NULL,
            notice_version TEXT NOT NULL,
            is_adult_confirmed INTEGER DEFAULT 1,
            consent_given INTEGER DEFAULT 1,
            given_at TEXT NOT NULL,
            withdrawn_at TEXT,
            non_biometric_alt TEXT NOT NULL
        )
        """
    )

    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS surveillance_cameras (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            camera_id TEXT UNIQUE NOT NULL,
            zone_code TEXT NOT NULL,
            source_type TEXT NOT NULL,
            source_uri TEXT NOT NULL,
            status TEXT DEFAULT 'Active',
            created_at TEXT NOT NULL
        )
        """
    )

    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS surveillance_alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            alert_uid TEXT UNIQUE NOT NULL,
            alert_type TEXT NOT NULL,
            camera_id TEXT NOT NULL,
            zone_code TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            confidence REAL DEFAULT 0.0,
            snapshot_filename TEXT,
            expires_at TEXT NOT NULL,
            status TEXT DEFAULT 'Pending Review',
            reviewed_by TEXT,
            reviewed_at TEXT,
            notes TEXT
        )
        """
    )

    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS surveillance_attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_id TEXT NOT NULL,
            session_name TEXT NOT NULL,
            attendance_date TEXT NOT NULL,
            zone_code TEXT NOT NULL,
            camera_id TEXT NOT NULL,
            first_seen TEXT NOT NULL,
            last_seen TEXT NOT NULL,
            recognition_count INTEGER DEFAULT 1,
            max_confidence REAL DEFAULT 0.0,
            status TEXT DEFAULT 'Present',
            is_manual_correction INTEGER DEFAULT 0,
            updated_at TEXT NOT NULL
        )
        """
    )

    connection.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS idx_surv_attendance_unique
        ON surveillance_attendance(person_id, session_name, attendance_date)
        """
    )

    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS surveillance_audit_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            actor TEXT NOT NULL,
            action TEXT NOT NULL,
            target_record TEXT NOT NULL,
            details TEXT,
            timestamp TEXT NOT NULL
        )
        """
    )

    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS evaluation_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            scenario_name TEXT NOT NULL,
            lighting TEXT DEFAULT 'Normal',
            camera_angle TEXT DEFAULT 'Front',
            distance TEXT DEFAULT 'Near (1.5-3m)',
            reg_threshold REAL DEFAULT 0.38,
            low_threshold REAL DEFAULT 0.28,
            tp INTEGER DEFAULT 0,
            fp INTEGER DEFAULT 0,
            tn INTEGER DEFAULT 0,
            fn INTEGER DEFAULT 0,
            fmr REAL DEFAULT 0.0,
            fnmr REAL DEFAULT 0.0,
            precision_score REAL DEFAULT 0.0,
            recall_score REAL DEFAULT 0.0,
            f1_score REAL DEFAULT 0.0,
            attendance_correct INTEGER DEFAULT 0,
            attendance_total INTEGER DEFAULT 0,
            attendance_accuracy REAL DEFAULT 0.0,
            notes TEXT,
            created_at TEXT NOT NULL
        )
        """
    )

    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS fest_entry_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            log_uid TEXT UNIQUE NOT NULL,
            event_id TEXT NOT NULL,
            event_name TEXT NOT NULL,
            zone_code TEXT NOT NULL,
            camera_source TEXT,
            classification TEXT NOT NULL,
            person_id TEXT,
            student_name TEXT,
            prn TEXT,
            confidence REAL DEFAULT 0.0,
            detected_at TEXT NOT NULL,
            detected_date TEXT NOT NULL,
            snapshot_filename TEXT,
            review_status TEXT DEFAULT 'Pending Review',
            notes TEXT
        )
        """
    )

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    default_cameras = [
        ("CAM-01", "G01", "webcam", "0", "Active", now),
        ("CAM-02", "B1-F1", "recorded_clip", "upload", "Active", now),
    ]
    for cam in default_cameras:
        connection.execute(
            """
            INSERT OR IGNORE INTO surveillance_cameras
            (camera_id, zone_code, source_type, source_uri, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            cam,
        )

    connection.commit()


def log_audit(connection, actor: str, action: str, target_record: str, details: str = "") -> None:
    """Write an immutable accountability record to surveillance_audit_logs."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    connection.execute(
        """
        INSERT INTO surveillance_audit_logs (actor, action, target_record, details, timestamp)
        VALUES (?, ?, ?, ?, ?)
        """,
        (actor, action, target_record, details, now),
    )


def enroll_person_with_consent(
    connection,
    person_id: str,
    full_name: str,
    role: str,
    embeddings: List[Tuple[str, np.ndarray]],
    actor: str = "admin",
    replace_existing: bool = False,
) -> None:
    """Create/update an adult volunteer person record, consent record, and encrypted embeddings."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    connection.execute(
        """
        INSERT INTO surveillance_persons (person_id, full_name, role, status, created_at)
        VALUES (?, ?, ?, 'Active', ?)
        ON CONFLICT(person_id) DO UPDATE SET
            full_name = excluded.full_name,
            role = excluded.role,
            status = 'Active'
        """,
        (person_id, full_name, role, now),
    )

    # Record active consent if not already active
    active_consent = connection.execute(
        """
        SELECT id FROM person_consents
        WHERE person_id = ? AND consent_given = 1 AND withdrawn_at IS NULL
        """,
        (person_id,),
    ).fetchone()
    if active_consent is None:
        connection.execute(
            """
            INSERT INTO person_consents (
                person_id, purpose, notice_version, is_adult_confirmed,
                consent_given, given_at, withdrawn_at, non_biometric_alt
            )
            VALUES (?, ?, ?, 1, 1, ?, NULL, ?)
            """,
            (person_id, CONSENT_PURPOSE, CONSENT_NOTICE_VERSION, now, NON_BIOMETRIC_ALT),
        )

    if replace_existing:
        connection.execute("DELETE FROM face_embeddings WHERE person_id = ?", (person_id,))

    for label, vec in embeddings:
        connection.execute(
            """
            INSERT INTO face_embeddings (person_id, embedding_enc, sample_label, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (person_id, encrypt_embedding(vec), label, now),
        )

    log_audit(
        connection,
        actor,
        "ENROLL_WITH_CONSENT",
        person_id,
        f"Enrolled {len(embeddings)} encrypted face sample(s), notice {CONSENT_NOTICE_VERSION}.",
    )
    connection.commit()


def withdraw_consent_and_delete_embeddings(
    connection, person_id: str, actor: str = "admin"
) -> int:
    """Withdraw consent, delete all stored face embeddings, and log withdrawal."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cur = connection.execute("DELETE FROM face_embeddings WHERE person_id = ?", (person_id,))
    deleted = cur.rowcount

    connection.execute(
        "UPDATE surveillance_persons SET status = 'Withdrawn' WHERE person_id = ?",
        (person_id,),
    )
    connection.execute(
        """
        UPDATE person_consents
        SET consent_given = 0, withdrawn_at = ?
        WHERE person_id = ? AND withdrawn_at IS NULL
        """,
        (now, person_id),
    )
    log_audit(
        connection,
        actor,
        "WITHDRAW_CONSENT",
        person_id,
        f"Consent withdrawn; deleted {deleted} encrypted face embedding(s).",
    )
    connection.commit()
    return deleted


def load_active_enrolled_embeddings(connection) -> List[Dict[str, Any]]:
    """Load decrypted embeddings ONLY for active persons with unwithdrawn consent."""
    rows = connection.execute(
        """
        SELECT
            e.person_id,
            p.full_name,
            p.role,
            e.embedding_enc
        FROM face_embeddings AS e
        INNER JOIN surveillance_persons AS p
            ON e.person_id = p.person_id
        INNER JOIN person_consents AS c
            ON e.person_id = c.person_id
        WHERE p.status = 'Active'
          AND c.consent_given = 1
          AND c.withdrawn_at IS NULL
        """
    ).fetchall()

    grouped: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        pid = row["person_id"]
        if pid not in grouped:
            grouped[pid] = {
                "person_id": pid,
                "full_name": row["full_name"],
                "role": row["role"],
                "embeddings": [],
            }
        try:
            grouped[pid]["embeddings"].append(decrypt_embedding(row["embedding_enc"]))
        except Exception:
            continue
    return list(grouped.values())


def create_surveillance_alert(
    connection,
    alert_type: str,
    camera_id: str,
    zone_code: str,
    confidence: float,
    snapshot_filename: Optional[str] = None,
    notes: str = "",
) -> str:
    """Create a human-review alert (never labeled 'suspect')."""
    now_dt = datetime.now()
    now_str = now_dt.strftime("%Y-%m-%d %H:%M:%S")
    expires_str = (now_dt + timedelta(days=DEFAULT_RETENTION_DAYS)).strftime("%Y-%m-%d %H:%M:%S")
    alert_uid = f"ALT-{uuid.uuid4().hex[:8].upper()}"

    connection.execute(
        """
        INSERT INTO surveillance_alerts (
            alert_uid, alert_type, camera_id, zone_code, timestamp,
            confidence, snapshot_filename, expires_at, status, notes
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'Pending Review', ?)
        """,
        (
            alert_uid,
            alert_type,
            camera_id,
            zone_code,
            now_str,
            round(float(confidence), 3),
            snapshot_filename,
            expires_str,
            notes,
        ),
    )
    connection.commit()
    return alert_uid


def record_rule_based_attendance(
    connection,
    person_id: str,
    session_name: str,
    zone_code: str,
    camera_id: str,
    confidence: float,
    hit_count: int,
    actor: str = "ai-pipeline",
) -> bool:
    """Record one attendance entry per person per session once rule conditions are met."""
    now_dt = datetime.now()
    today = now_dt.strftime("%Y-%m-%d")
    now_str = now_dt.strftime("%Y-%m-%d %H:%M:%S")

    existing = connection.execute(
        """
        SELECT id, recognition_count, max_confidence
        FROM surveillance_attendance
        WHERE person_id = ? AND session_name = ? AND attendance_date = ?
        """,
        (person_id, session_name, today),
    ).fetchone()

    if existing is None:
        connection.execute(
            """
            INSERT INTO surveillance_attendance (
                person_id, session_name, attendance_date, zone_code, camera_id,
                first_seen, last_seen, recognition_count, max_confidence,
                status, is_manual_correction, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'Present', 0, ?)
            """,
            (
                person_id,
                session_name,
                today,
                zone_code,
                camera_id,
                now_str,
                now_str,
                hit_count,
                round(float(confidence), 3),
                now_str,
            ),
        )
        log_audit(
            connection,
            actor,
            "AUTO_ATTENDANCE_MARKED",
            f"{person_id}@{session_name}",
            f"Zone {zone_code}, Camera {camera_id}, conf={confidence:.2f}, hits={hit_count}",
        )
        connection.commit()
        return True

    new_count = int(existing["recognition_count"] or 0) + hit_count
    new_max = max(float(existing["max_confidence"] or 0.0), float(confidence))
    connection.execute(
        """
        UPDATE surveillance_attendance
        SET last_seen = ?, recognition_count = ?, max_confidence = ?, updated_at = ?
        WHERE id = ?
        """,
        (now_str, new_count, round(new_max, 3), now_str, existing["id"]),
    )
    connection.commit()
    return False


def purge_expired_snapshots(connection) -> int:
    """Delete expired alert snapshots from disk and clear expired DB snapshot refs."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    rows = connection.execute(
        """
        SELECT id, snapshot_filename
        FROM surveillance_alerts
        WHERE expires_at < ? AND snapshot_filename IS NOT NULL AND snapshot_filename != ''
        """,
        (now_str,),
    ).fetchall()

    removed = 0
    for row in rows:
        fpath = ALERT_SNAPSHOTS_DIR / row["snapshot_filename"]
        if fpath.exists():
            try:
                os.remove(fpath)
            except OSError:
                pass
        connection.execute(
            "UPDATE surveillance_alerts SET snapshot_filename = NULL WHERE id = ?",
            (row["id"],),
        )
        removed += 1

    if removed:
        log_audit(connection, "system", "PURGE_EXPIRED_SNAPSHOTS", "surveillance_alerts", f"Purged {removed} expired snapshots.")
        connection.commit()
    return removed


def load_fest_registered_embeddings(connection, event_id: str = "") -> Tuple[List[Dict[str, Any]], set]:
    """Load active face embeddings and the set of person_ids/PRNs registered for the selected fest event."""
    enrolled = load_active_enrolled_embeddings(connection)
    if event_id and event_id != "ALL":
        reg_rows = connection.execute(
            "SELECT DISTINCT TRIM(prn) AS prn, LOWER(TRIM(email)) AS email FROM registrations WHERE event_id = ?",
            (event_id,),
        ).fetchall()
    else:
        reg_rows = connection.execute(
            "SELECT DISTINCT TRIM(prn) AS prn, LOWER(TRIM(email)) AS email FROM registrations"
        ).fetchall()

    registered_ids = set()
    for r in reg_rows:
        if r["prn"]:
            registered_ids.add(r["prn"].strip().lower())
        if r["email"]:
            registered_ids.add(r["email"].strip().lower())
    return enrolled, registered_ids


def create_fest_entry_log(
    connection,
    event_id: str,
    event_name: str,
    zone_code: str,
    camera_source: str,
    classification: str,
    confidence: float,
    person_id: Optional[str] = None,
    student_name: Optional[str] = None,
    prn: Optional[str] = None,
    snapshot_filename: Optional[str] = None,
    notes: str = "",
    detected_at: Optional[str] = None,
) -> str:
    """Persist a Fest Registered / Unregistered / Low-Confidence entry log for multi-day review."""
    now_dt = datetime.now()
    ts_str = detected_at or now_dt.strftime("%Y-%m-%d %H:%M:%S")
    date_str = ts_str[:10]
    log_uid = f"FST-{uuid.uuid4().hex[:8].upper()}"
    review_status = "Verified Registered" if classification == "Registered" else "Pending Review"

    connection.execute(
        """
        INSERT INTO fest_entry_logs (
            log_uid, event_id, event_name, zone_code, camera_source,
            classification, person_id, student_name, prn, confidence,
            detected_at, detected_date, snapshot_filename, review_status, notes
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            log_uid,
            event_id,
            event_name,
            zone_code,
            camera_source,
            classification,
            person_id,
            student_name,
            prn,
            round(float(confidence), 3),
            ts_str,
            date_str,
            snapshot_filename,
            review_status,
            notes,
        ),
    )
    connection.commit()
    return log_uid


def query_fest_entry_logs(
    connection,
    event_id: str = "",
    date_filter: str = "",
    zone_code: str = "",
    classification: str = "",
) -> List[Dict[str, Any]]:
    """Query persistent fest entry logs across days with optional filters."""
    sql = """
        SELECT
            f.*,
            COALESCE(z.zone_name, f.zone_code) AS zone_name,
            COALESCE(z.parent_zone, 'Campus') AS parent_zone
        FROM fest_entry_logs AS f
        LEFT JOIN crowd_zones AS z ON f.zone_code = z.zone_code
        WHERE 1=1
    """
    params: List[Any] = []
    if event_id and event_id != "ALL":
        sql += " AND f.event_id = ?"
        params.append(event_id)
    if date_filter:
        sql += " AND f.detected_date = ?"
        params.append(date_filter)
    if zone_code:
        sql += " AND f.zone_code = ?"
        params.append(zone_code)
    if classification:
        sql += " AND f.classification = ?"
        params.append(classification)

    sql += " ORDER BY f.detected_at DESC, f.id DESC"
    return [dict(r) for r in connection.execute(sql, params).fetchall()]


def get_fest_entry_stats(
    connection,
    event_id: str = "",
    date_filter: str = "",
    zone_code: str = "",
) -> Dict[str, Any]:
    """Compute counts of Total Registered for Fest, Registered Entered, Unregistered Came, and Low-Confidence."""
    if event_id and event_id != "ALL":
        total_registered_for_fest = connection.execute(
            "SELECT COUNT(*) FROM registrations WHERE event_id = ?",
            (event_id,),
        ).fetchone()[0]
        qr_checked_in = connection.execute(
            "SELECT COUNT(*) FROM registrations WHERE event_id = ? AND checked_in = 1",
            (event_id,),
        ).fetchone()[0]
    else:
        total_registered_for_fest = connection.execute(
            "SELECT COUNT(*) FROM registrations"
        ).fetchone()[0]
        qr_checked_in = connection.execute(
            "SELECT COUNT(*) FROM registrations WHERE checked_in = 1"
        ).fetchone()[0]

    logs = query_fest_entry_logs(
        connection,
        event_id=event_id,
        date_filter=date_filter,
        zone_code=zone_code,
    )

    unique_reg_entered = {
        (r.get("person_id") or r.get("prn") or r["log_uid"]).lower()
        for r in logs
        if r["classification"] == "Registered"
    }
    unregistered_came = sum(1 for r in logs if r["classification"] == "Unregistered")
    low_conf_count = sum(1 for r in logs if r["classification"] == "Low-Confidence")

    return {
        "total_registered_for_fest": int(total_registered_for_fest),
        "qr_checked_in": int(qr_checked_in),
        "registered_entered_ai": len(unique_reg_entered),
        "unregistered_came": unregistered_came,
        "low_confidence_count": low_conf_count,
        "total_logs": len(logs),
    }
