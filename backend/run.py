"""Launcher that configures Flask to use the frontend templates and static files."""

import secrets
from pathlib import Path

# Point Flask at the frontend folder for templates and static assets
PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"

# Import the original app (untouched)
import app as application
from crowd_monitoring import configure_crowd_module
from fest_tracking import configure_fest_module
from phase1_routes import configure_phase1_module

application.app.template_folder = str(FRONTEND_DIR / "templates")
application.app.static_folder = str(FRONTEND_DIR / "static")
application.app.config["MAX_CONTENT_LENGTH"] = 512 * 1024 * 1024  # 512 MB max video upload


def backfill_missing_qr_tokens():
    """Assign QR tokens to legacy registration rows that lack one."""
    connection = application.get_db_connection()
    try:
        rows = connection.execute(
            "SELECT id FROM registrations WHERE qr_token IS NULL OR TRIM(qr_token) = ''"
        ).fetchall()
        for row in rows:
            connection.execute(
                "UPDATE registrations SET qr_token = ? WHERE id = ?",
                (secrets.token_urlsafe(32), row["id"]),
            )
        if rows:
            connection.commit()
    finally:
        connection.close()


application.init_db()
backfill_missing_qr_tokens()
configure_crowd_module(application.app, application.get_db_connection)
configure_phase1_module(application.app, application.get_db_connection)
configure_fest_module(application.app, application.get_db_connection)


if __name__ == "__main__":
    application.app.run(host="127.0.0.1", port=8000, debug=False)
