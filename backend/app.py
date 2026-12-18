"""Student Event Registration — Flask backend with QR tickets and volunteer attendance."""

import base64
import hashlib
import io
import os
import secrets
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

import qrcode
import requests
from dotenv import load_dotenv
from flask import (
    Flask, render_template, request, redirect,
    url_for, session, jsonify
)

# Load environment variables
load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DATABASE = BASE_DIR / "registrations.db"

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY") or secrets.token_hex(32)

# Brevo configuration
BREVO_API_KEY = os.getenv("BREVO_API_KEY")
SENDER_EMAIL = os.getenv("SENDER_EMAIL")
BREVO_URL = "https://api.brevo.com/v3/smtp/email"

# Admin credentials
ADMIN_USERNAME = os.getenv("ADMIN_USERNAME")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD")

# Volunteer credentials
VOLUNTEER_USERNAME = os.getenv("VOLUNTEER_USERNAME")
VOLUNTEER_PASSWORD = os.getenv("VOLUNTEER_PASSWORD")


# =====================================================
# DATABASE
# =====================================================

def get_db_connection():
    connection = sqlite3.connect(DATABASE, timeout=10)
    connection.row_factory = sqlite3.Row
    return connection


def init_db():

    connection = get_db_connection()

    connection.execute("""
        CREATE TABLE IF NOT EXISTS registrations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            prn TEXT NOT NULL,
            email TEXT NOT NULL,
            event_id TEXT NOT NULL
        )
    """)

    connection.execute("""
        CREATE TABLE IF NOT EXISTS pending_registrations (
            token TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            prn TEXT NOT NULL,
            email TEXT NOT NULL,
            event_id TEXT NOT NULL,
            otp_hash TEXT NOT NULL,
            expires_at REAL NOT NULL,
            attempts INTEGER DEFAULT 0
        )
    """)

    connection.execute("""
        CREATE TABLE IF NOT EXISTS pending_ticket_access (
            token TEXT PRIMARY KEY,
            email TEXT NOT NULL,
            otp_hash TEXT NOT NULL,
            expires_at REAL NOT NULL,
            attempts INTEGER DEFAULT 0
        )
    """)

    connection.execute("""
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_id TEXT UNIQUE NOT NULL,
            event_name TEXT NOT NULL,
            description TEXT,
            event_date TEXT,
            registration_deadline TEXT,
            capacity INTEGER,
            is_open INTEGER DEFAULT 1
        )
    """)

    columns = {
        row["name"]
        for row in connection.execute(
            "PRAGMA table_info(registrations)"
        ).fetchall()
    }

    if "qr_token" not in columns:
        connection.execute(
            "ALTER TABLE registrations ADD COLUMN qr_token TEXT"
        )

    if "checked_in" not in columns:
        connection.execute("""
            ALTER TABLE registrations
            ADD COLUMN checked_in INTEGER DEFAULT 0
        """)

    if "checked_in_at" not in columns:
        connection.execute(
            "ALTER TABLE registrations ADD COLUMN checked_in_at TEXT"
        )

    connection.execute("""
        CREATE UNIQUE INDEX IF NOT EXISTS idx_registrations_qr_token
        ON registrations(qr_token)
    """)

    # AI Crowd Monitoring: persistent campus zones and analysis metadata.
    # Original uploaded videos will NOT be stored in these tables.
    connection.execute("""
        CREATE TABLE IF NOT EXISTS crowd_zones (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            zone_code TEXT UNIQUE NOT NULL,
            zone_name TEXT NOT NULL,
            parent_zone TEXT,
            description TEXT,
            is_active INTEGER DEFAULT 1
        )
    """)

    connection.execute("""
        CREATE TABLE IF NOT EXISTS crowd_analyses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            video_label TEXT NOT NULL,
            zone_code TEXT NOT NULL,
            event_name TEXT,
            recorded_at TEXT,
            analysed_at TEXT NOT NULL,
            people_detected INTEGER DEFAULT 0,
            crowd_level TEXT DEFAULT 'Pending',
            confidence REAL,
            status TEXT DEFAULT 'Completed',
            notes TEXT
        )
    """)

    connection.commit()
    connection.close()


# =====================================================
# EMAIL OTP
# =====================================================

def send_otp_email(receiver_email, otp):

    if not BREVO_API_KEY or not SENDER_EMAIL:
        return False

    headers = {
        "accept": "application/json",
        "api-key": BREVO_API_KEY,
        "content-type": "application/json"
    }

    data = {
        "sender": {
            "name": "VIT Student Registration",
            "email": SENDER_EMAIL
        },
        "to": [{"email": receiver_email}],
        "subject": "Your VIT Registration OTP",
        "textContent": (
            f"Your OTP is {otp}. "
            "It is valid for 5 minutes. "
            "Do not share this OTP with anyone."
        )
    }

    try:
        response = requests.post(
            BREVO_URL,
            headers=headers,
            json=data,
            timeout=20
        )

        print("BREVO STATUS:", response.status_code)
        return response.status_code == 201

    except requests.RequestException as error:
        print("EMAIL ERROR:", error)
        return False


# =====================================================
# STUDENT REGISTRATION
# =====================================================

@app.route("/")
def index():

    connection = get_db_connection()

    events = connection.execute("""
        SELECT event_id, event_name
        FROM events
        WHERE is_open = 1
        ORDER BY id DESC
    """).fetchall()

    connection.close()

    return render_template("index.html", events=events)


@app.route("/register", methods=["POST"])
def register():

    name = request.form.get("name", "").strip()
    prn = request.form.get("prn", "").strip()
    email = request.form.get("email", "").strip().lower()
    event_id = request.form.get("event_id", "").strip()

    if not all([name, prn, email, event_id]):
                return "All fields are required.", 400

    if not email.endswith("@vit.edu"):
        return "Please use your VIT college email address.", 400

    connection = get_db_connection()

    event = connection.execute("""
        SELECT event_id
        FROM events
        WHERE event_id = ? AND is_open = 1
    """, (event_id,)).fetchone()

    if event is None:
        connection.close()
        return "This event is unavailable for registration.", 400

    otp = str(secrets.randbelow(900000) + 100000)
    token = secrets.token_urlsafe(32)

    otp_hash = hashlib.sha256(
        (token + otp).encode()
    ).hexdigest()

    expires_at = time.time() + 300

    connection.execute(
        "DELETE FROM pending_registrations WHERE expires_at < ?",
        (time.time(),)
    )

    connection.execute("""
        INSERT INTO pending_registrations
        (token, name, prn, email, event_id, otp_hash, expires_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        token, name, prn, email, event_id,
        otp_hash, expires_at
    ))

    connection.commit()
    connection.close()

    email_sent = send_otp_email(email, otp)

    if not email_sent:

        connection = get_db_connection()

        connection.execute(
            "DELETE FROM pending_registrations WHERE token = ?",
            (token,)
        )

        connection.commit()
        connection.close()

        return "OTP email could not be sent. Please try again.", 500

    session["pending_token"] = token
    return redirect(url_for("verify_otp"))


@app.route("/verify-otp", methods=["GET", "POST"])
def verify_otp():

    token = session.get("pending_token")

    if not token:
        return redirect(url_for("index"))

    connection = get_db_connection()

    pending = connection.execute(
        "SELECT * FROM pending_registrations WHERE token = ?",
        (token,)
    ).fetchone()

    if not pending:
        connection.close()
        session.pop("pending_token", None)
        return redirect(url_for("index"))

    if time.time() > pending["expires_at"]:

        connection.execute(
            "DELETE FROM pending_registrations WHERE token = ?",
            (token,)
        )

        connection.commit()
        connection.close()
        session.pop("pending_token", None)

        return render_template(
            "verify_otp.html",
            error="OTP expired. Please register again."
        )

    if request.method == "POST":

        entered_otp = request.form.get("otp", "").strip()

        if not entered_otp.isdigit() or len(entered_otp) != 6:
            connection.close()
            return render_template(
                "verify_otp.html",
                error="Enter a valid 6-digit OTP."
            )

        entered_hash = hashlib.sha256(
            (token + entered_otp).encode()
        ).hexdigest()

        if not secrets.compare_digest(
            entered_hash, pending["otp_hash"]
        ):

            new_attempts = pending["attempts"] + 1

            if new_attempts >= 5:

                connection.execute(
                    "DELETE FROM pending_registrations WHERE token = ?",
                    (token,)
                )

                connection.commit()
                connection.close()
                session.pop("pending_token", None)

                return render_template(
                    "verify_otp.html",
                    error="Too many incorrect attempts. Please register again."
                )

            connection.execute("""
                UPDATE pending_registrations
                SET attempts = ?
                WHERE token = ?
            """, (new_attempts, token))

            connection.commit()
            connection.close()

            return render_template(
                "verify_otp.html",
                error=f"Incorrect OTP. {5 - new_attempts} attempts remaining."
            )

        qr_token = secrets.token_urlsafe(32)

        connection.execute("""
            INSERT INTO registrations
            (name, prn, email, event_id, qr_token, checked_in)
            VALUES (?, ?, ?, ?, ?, 0)
        """, (
            pending["name"],
            pending["prn"],
            pending["email"],
            pending["event_id"],
            qr_token
        ))

        connection.execute(
            "DELETE FROM pending_registrations WHERE token = ?",
            (token,)
        )

        connection.commit()
        connection.close()

        session.pop("pending_token", None)

        return redirect(url_for("ticket", qr_token=qr_token))

    connection.close()
    return render_template("verify_otp.html", error=None)


# =====================================================
# MY REGISTRATIONS
# =====================================================

@app.route("/my-registrations", methods=["GET", "POST"])
def my_registrations():

    if request.method == "POST":

        email = request.form.get("email", "").strip().lower()

        if not email.endswith("@vit.edu"):
            return render_template(
                "my_registrations.html",
                error="Please enter a valid VIT college email."
            )

        connection = get_db_connection()

        student = connection.execute("""
            SELECT id
            FROM registrations
            WHERE LOWER(email) = ?
            LIMIT 1
        """, (email,)).fetchone()

        if student is None:
            connection.close()
            return render_template(
                "my_registrations.html",
                error="No registrations found for this email address."
            )

        otp = str(secrets.randbelow(900000) + 100000)
        token = secrets.token_urlsafe(32)

        otp_hash = hashlib.sha256(
            (token + otp).encode()
        ).hexdigest()

        expires_at = time.time() + 300

        connection.execute("""
            DELETE FROM pending_ticket_access
            WHERE email = ?
        """, (email,))

        connection.execute("""
            DELETE FROM pending_ticket_access
            WHERE expires_at < ?
        """, (time.time(),))

        connection.execute("""
            INSERT INTO pending_ticket_access
            (token, email, otp_hash, expires_at)
            VALUES (?, ?, ?, ?)
        """, (token, email, otp_hash, expires_at))

        connection.commit()
        connection.close()
        email_sent = send_otp_email(email, otp)

        if not email_sent:

            connection = get_db_connection()

            connection.execute(
                "DELETE FROM pending_ticket_access WHERE token = ?",
                (token,)
            )

            connection.commit()
            connection.close()

            return render_template(
                "my_registrations.html",
                error="OTP could not be sent. Please try again."
            )

        session["ticket_access_token"] = token
        return redirect(url_for("verify_ticket_access"))

    return render_template("my_registrations.html", error=None)


@app.route("/verify-ticket-access", methods=["GET", "POST"])
def verify_ticket_access():

    token = session.get("ticket_access_token")

    if not token:
        return redirect(url_for("my_registrations"))

    connection = get_db_connection()

    pending = connection.execute("""
        SELECT *
        FROM pending_ticket_access
        WHERE token = ?
    """, (token,)).fetchone()

    if pending is None:
        connection.close()
        session.pop("ticket_access_token", None)
        return redirect(url_for("my_registrations"))

    if time.time() > pending["expires_at"]:

        connection.execute(
            "DELETE FROM pending_ticket_access WHERE token = ?",
            (token,)
        )

        connection.commit()
        connection.close()
        session.pop("ticket_access_token", None)

        return render_template(
            "verify_ticket_otp.html",
            error="OTP expired. Please request a new OTP."
        )

    if request.method == "POST":

        entered_otp = request.form.get("otp", "").strip()

        if not entered_otp.isdigit() or len(entered_otp) != 6:
            connection.close()
            return render_template(
                "verify_ticket_otp.html",
                error="Enter a valid 6-digit OTP."
            )

        entered_hash = hashlib.sha256(
            (token + entered_otp).encode()
        ).hexdigest()

        if not secrets.compare_digest(
            entered_hash, pending["otp_hash"]
        ):

            new_attempts = pending["attempts"] + 1

            if new_attempts >= 5:

                connection.execute(
                    "DELETE FROM pending_ticket_access WHERE token = ?",
                    (token,)
                )

                connection.commit()
                connection.close()
                session.pop("ticket_access_token", None)

                return render_template(
                    "verify_ticket_otp.html",
                    error="Too many incorrect attempts. Please request a new OTP."
                )

            connection.execute("""
                UPDATE pending_ticket_access
                SET attempts = ?
                WHERE token = ?
            """, (new_attempts, token))

            connection.commit()
            connection.close()

            return render_template(
                "verify_ticket_otp.html",
                error=f"Incorrect OTP. {5 - new_attempts} attempts remaining."
            )

        verified_email = pending["email"]

        connection.execute(
            "DELETE FROM pending_ticket_access WHERE token = ?",
            (token,)
        )

        connection.commit()
        connection.close()

        session.pop("ticket_access_token", None)
        session["verified_ticket_email"] = verified_email

        return redirect(url_for("my_event_tickets"))

    connection.close()
    return render_template("verify_ticket_otp.html", error=None)


@app.route("/my-event-tickets")
def my_event_tickets():

    email = session.get("verified_ticket_email")

    if not email:
        return redirect(url_for("my_registrations"))

    connection = get_db_connection()

    student_registrations = connection.execute("""
        SELECT
            r.name,
            r.event_id,
            r.qr_token,
            r.checked_in,
            r.checked_in_at,
            e.event_name,
            e.event_date
        FROM registrations AS r
        LEFT JOIN events AS e
        ON r.event_id = e.event_id
        WHERE LOWER(r.email) = ?
        ORDER BY r.id DESC
    """, (email,)).fetchall()

    connection.close()

    return render_template(
        "my_event_tickets.html",
        registrations=student_registrations
    )


# =====================================================
# STUDENT TICKET
# =====================================================

@app.route("/ticket/<qr_token>")
def ticket(qr_token):

    connection = get_db_connection()

    registration = connection.execute("""
        SELECT
            r.name,
            r.event_id,
            r.checked_in,
            r.checked_in_at,
            e.event_name,
            e.event_date
        FROM registrations AS r
        LEFT JOIN events AS e
        ON e.event_id = r.event_id
        WHERE r.qr_token = ?
    """, (qr_token,)).fetchone()

    connection.close()

    if registration is None:
        return "Ticket not found or invalid.", 404

    qr_image = None

    if not registration["checked_in"]:

        qr = qrcode.QRCode(
            version=None,
            error_correction=qrcode.constants.ERROR_CORRECT_M,
            box_size=8,
            border=4
        )

        qr.add_data(qr_token)
        qr.make(fit=True)

        image = qr.make_image(
            fill_color="black",
            back_color="white"
        )

        image_buffer = io.BytesIO()
        image.save(image_buffer, format="PNG")

        qr_image = base64.b64encode(
            image_buffer.getvalue()
        ).decode("ascii")

    return render_template(
        "ticket.html",
        registration=registration,
        qr_image=qr_image
    )


# =====================================================
# VOLUNTEER SECTION
# =====================================================

@app.route("/volunteer-login", methods=["GET", "POST"])
def volunteer_login():

    if request.method == "POST":

        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        if (
            VOLUNTEER_USERNAME
            and VOLUNTEER_PASSWORD
            and username == VOLUNTEER_USERNAME
            and password == VOLUNTEER_PASSWORD
        ):

            session["volunteer_logged_in"] = True
            return redirect(url_for("volunteer_scanner"))

        return render_template(
            "volunteer_login.html",
            error="Invalid volunteer username or password."
        )

    return render_template("volunteer_login.html", error=None)

@app.route("/volunteer-logout")
def volunteer_logout():

    session.pop("volunteer_logged_in", None)
    return redirect(url_for("volunteer_login"))


# Volunteer scanner page

@app.route("/volunteer-scanner")
def volunteer_scanner():

    if not session.get("volunteer_logged_in"):
        return redirect(url_for("volunteer_login"))

    connection = get_db_connection()

    # Overall attendance statistics
    stats = connection.execute("""
        SELECT
            COUNT(*) AS total_registered,
            SUM(CASE WHEN checked_in = 1 THEN 1 ELSE 0 END)
            AS total_scanned
        FROM registrations
    """).fetchone()

    total_registered = stats["total_registered"]
    total_scanned = stats["total_scanned"] or 0
    remaining = total_registered - total_scanned

    # Event-wise attendance statistics
    event_stats = connection.execute("""
        SELECT
            r.event_id,
            COALESCE(e.event_name, r.event_id) AS event_name,
            COUNT(*) AS total_registered,
            SUM(
                CASE WHEN r.checked_in = 1 THEN 1 ELSE 0 END
            ) AS total_scanned
        FROM registrations AS r
        LEFT JOIN events AS e
        ON r.event_id = e.event_id
        GROUP BY r.event_id, e.event_name
        ORDER BY event_name
    """).fetchall()

    connection.close()

    return render_template(
        "volunteer_scanner.html",
        total_registered=total_registered,
        total_scanned=total_scanned,
        remaining=remaining,
        event_stats=event_stats
    )



# Process QR scan and mark attendance exactly once
@app.route("/scan-ticket", methods=["POST"])
def scan_ticket():

    if not session.get("volunteer_logged_in"):
        return jsonify({
            "status": "error",
            "message": "Volunteer login required."
        }), 401

    data = request.get_json(silent=True) or {}
    token = data.get("token", "").strip()

    if not token or len(token) > 200:
        return jsonify({
            "status": "invalid",
            "message": "Invalid QR code."
        }), 400

    connection = get_db_connection()

    try:

        now = datetime.now(timezone.utc).isoformat(timespec="seconds")

        cursor = connection.execute("""
            UPDATE registrations
            SET checked_in = 1,
                checked_in_at = ?
            WHERE qr_token = ?
              AND checked_in = 0
              AND qr_token IS NOT NULL
        """, (now, token))

        connection.commit()

        if cursor.rowcount == 1:

            return jsonify({
                "status": "success",
                "message": "Attendance marked successfully."
            })

        registration = connection.execute("""
            SELECT checked_in
            FROM registrations
            WHERE qr_token = ?
        """, (token,)).fetchone()

        if registration is None:

            return jsonify({
                "status": "invalid",
                "message": "Invalid ticket. QR code not found."
            }), 404

        return jsonify({
            "status": "already_used",
            "message": "Attendance has already been marked for this ticket."
        })

    finally:
        connection.close()


# =====================================================
# ADMIN SECTION
# =====================================================

@app.route("/admin-login", methods=["GET", "POST"])
def admin_login():

    if request.method == "POST":

        username = request.form.get("username", "")
        password = request.form.get("password", "")

        if (
            ADMIN_USERNAME
            and ADMIN_PASSWORD
            and username == ADMIN_USERNAME
            and password == ADMIN_PASSWORD
        ):

            session["admin_logged_in"] = True
            return redirect(url_for("admin_dashboard"))

        return render_template(
            "login.html",
            error="Invalid username or password"
        )

    return render_template("login.html")


@app.route("/admin-dashboard")
def admin_dashboard():

    if not session.get("admin_logged_in"):
        return redirect(url_for("admin_login"))

    connection = get_db_connection()

    total_students = connection.execute(
        "SELECT COUNT(*) FROM registrations"
    ).fetchone()[0]

    total_events = connection.execute(
        "SELECT COUNT(*) FROM events"
    ).fetchone()[0]

    connection.close()

    return render_template(
        "dashboard.html",
        total_students=total_students,
        total_events=total_events
    )


@app.route("/manage-events")
def manage_events():

    if not session.get("admin_logged_in"):
        return redirect(url_for("admin_login"))

    connection = get_db_connection()

    events = connection.execute("""
        SELECT *
        FROM events
        ORDER BY id DESC
    """).fetchall()

    connection.close()

    return render_template(
        "manage_events.html",
        events=events
    )


@app.route("/toggle-event/<event_id>", methods=["POST"])
def toggle_event(event_id):

    if not session.get("admin_logged_in"):
        return redirect(url_for("admin_login"))

    connection = get_db_connection()

    event = connection.execute(
        "SELECT is_open FROM events WHERE event_id = ?",
        (event_id,)
    ).fetchone()

    if event is None:
        connection.close()
        return "Event not found.", 404

    new_status = 0 if event["is_open"] == 1 else 1

    connection.execute(
        "UPDATE events SET is_open = ? WHERE event_id = ?",
        (new_status, event_id)
    )

    connection.commit()
    connection.close()

    return redirect(url_for("manage_events"))


@app.route("/create-event", methods=["GET", "POST"])
def create_event():

    if not session.get("admin_logged_in"):
        return redirect(url_for("admin_login"))

    if request.method == "POST":

        event_id = request.form.get("event_id", "").strip()
        event_name = request.form.get("event_name", "").strip()
        description = request.form.get("description", "").strip()
        event_date = request.form.get("event_date", "")

        registration_deadline = request.form.get(
            "registration_deadline", ""
        )

        capacity_input = request.form.get("capacity", "").strip()

        if not event_id or not event_name:
            return "Event ID and Event Name are required.", 400

        if capacity_input:

            try:
                capacity = int(capacity_input)

                if capacity < 1:
                    return "Capacity must be at least 1.", 400

            except ValueError:
                return "Please enter a valid capacity.", 400

        else:
            capacity = None

        connection = get_db_connection()

        try:

            connection.execute("""
                INSERT INTO events
                (event_id, event_name, description, event_date,
                 registration_deadline, capacity)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                event_id,
                event_name,
                description,
                event_date,
                registration_deadline,
                capacity
            ))

            connection.commit()

        except sqlite3.IntegrityError:

            connection.close()
            return "This Event ID already exists. Please use a different ID.", 400

        connection.close()
        return redirect(url_for("admin_dashboard"))

    return render_template("create_event.html")


# =====================================================
# ADMIN ATTENDANCE REPORT
# =====================================================

@app.route("/attendance-report")
def attendance_report():

    if not session.get("admin_logged_in"):
        return redirect(url_for("admin_login"))

    selected_event = request.args.get("event_id", "").strip()

    connection = get_db_connection()

    # Get all events for the filter dropdown
    events = connection.execute("""
        SELECT event_id, event_name
        FROM events
        ORDER BY id DESC
    """).fetchall()

    # Overall or selected-event statistics
    if selected_event:

        stats = connection.execute("""
            SELECT
                COUNT(*) AS total_registered,
                SUM(CASE WHEN checked_in = 1 THEN 1 ELSE 0 END)
                AS total_present
            FROM registrations
            WHERE event_id = ?
        """, (selected_event,)).fetchone()

        students = connection.execute("""
            SELECT
                r.name,
                r.prn,
                r.email,
                r.event_id,
                r.checked_in,
                r.checked_in_at,
                COALESCE(e.event_name, r.event_id) AS event_name
            FROM registrations r
            LEFT JOIN events e
            ON r.event_id = e.event_id
            WHERE r.event_id = ?
            ORDER BY r.name
        """, (selected_event,)).fetchall()

    else:

        stats = connection.execute("""
            SELECT
                COUNT(*) AS total_registered,
                SUM(CASE WHEN checked_in = 1 THEN 1 ELSE 0 END)
                AS total_present
            FROM registrations
        """).fetchone()

        students = connection.execute("""
            SELECT
                r.name,
                r.prn,
                r.email,
                r.event_id,
                r.checked_in,
                r.checked_in_at,
                COALESCE(e.event_name, r.event_id) AS event_name
            FROM registrations r
            LEFT JOIN events e
            ON r.event_id = e.event_id
            ORDER BY r.id DESC
        """).fetchall()

    connection.close()

    total_registered = stats["total_registered"] or 0
    total_present = stats["total_present"] or 0
    total_absent = total_registered - total_present

    return render_template(
        "attendance_report.html",
        events=events,
        students=students,
        selected_event=selected_event,
        total_registered=total_registered,
        total_present=total_present,
        total_absent=total_absent
    )


# =====================================================
# AI CROWD MONITORING — ADMIN ONLY (INITIAL MODULE)
# =====================================================

@app.route("/admin-crowd-monitoring")
def crowd_dashboard():
    if not session.get("admin_logged_in"):
        return redirect(url_for("admin_login"))

    connection = get_db_connection()

    total_analyses = connection.execute(
        "SELECT COUNT(*) FROM crowd_analyses"
    ).fetchone()[0]

    total_zones = connection.execute(
        "SELECT COUNT(*) FROM crowd_zones WHERE is_active = 1"
    ).fetchone()[0]

    recent_analyses = connection.execute("""
        SELECT video_label, zone_code, recorded_at, analysed_at,
               people_detected, crowd_level, status
        FROM crowd_analyses
        ORDER BY id DESC
        LIMIT 10
    """).fetchall()

    connection.close()

    return render_template(
        "crowd_monitoring.html",
        total_analyses=total_analyses,
        total_zones=total_zones,
        recent_analyses=recent_analyses
    )


@app.route("/admin-logout")
def admin_logout():

    session.pop("admin_logged_in", None)
    return redirect(url_for("index"))


@app.route("/success")
def success():

    name = request.args.get("name", "Student")
    return render_template("success.html", name=name)


@app.route("/registrations")
def registrations():

    if not session.get("admin_logged_in"):
        return redirect(url_for("admin_login"))

    connection = get_db_connection()

    students = connection.execute(
        "SELECT * FROM registrations ORDER BY id DESC"
    ).fetchall()

    connection.close()

    return render_template(
        "registrations.html",
        students=students
    )


# =====================================================
# RUN APPLICATION
# =====================================================

if __name__ == "__main__":
    init_db()
    app.run(debug=True)