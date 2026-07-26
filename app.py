"""Flask entry point for Study Abroad Navigator.

Endpoints:
    GET  /                      landing / profile form
    POST /set_profile           persist profile, start session
    GET  /chat                  chat UI (requires session)
    GET  /about                 about page
    POST /api/chat              send a message, get RAG-generated reply
    GET  /api/scholarships      profile-filtered scholarships
    GET  /api/budget_estimate   structured cost breakdown
    GET  /api/timeline          month-by-month timeline
    POST /api/feedback          submit feedback (rating + comment)
    POST /api/reset             clear conversation history
    GET  /api/export            download chat history as text
    GET  /health                health check
"""
from __future__ import annotations

import io
import logging
from typing import Any, Dict

from flask import (
    Flask,
    flash,
    jsonify,
    make_response,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

from config import config
import database as db
from rag_engine import (
    RAGEngine,
    budget_estimate,
    readiness_report,
    scholarships_for,
    timeline_plan,
)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("app")


BD_DISTRICTS = [
    "Bagerhat", "Bandarban", "Barguna", "Barisal", "Bhola", "Bogra", "Brahmanbaria",
    "Chandpur", "Chapainawabganj", "Chittagong", "Chuadanga", "Comilla", "Cox's Bazar",
    "Dhaka", "Dinajpur", "Faridpur", "Feni", "Gaibandha", "Gazipur", "Gopalganj",
    "Habiganj", "Jamalpur", "Jessore", "Jhalokati", "Jhenaidah", "Joypurhat",
    "Khagrachari", "Khulna", "Kishoreganj", "Kurigram", "Kushtia", "Lakshmipur",
    "Lalmonirhat", "Madaripur", "Magura", "Manikganj", "Meherpur", "Moulvibazar",
    "Munshiganj", "Mymensingh", "Naogaon", "Narail", "Narayanganj", "Narsingdi",
    "Natore", "Netrokona", "Nilphamari", "Noakhali", "Pabna", "Panchagarh",
    "Patuakhali", "Pirojpur", "Rajbari", "Rajshahi", "Rangamati", "Rangpur",
    "Satkhira", "Shariatpur", "Sherpur", "Sirajganj", "Sunamganj", "Sylhet",
    "Tangail", "Thakurgaon", "Outside Bangladesh",
]

EDUCATION_LEVELS = ["HSC", "Bachelors", "Masters", "PhD"]
BUDGET_LEVELS = ["Low", "Medium", "High"]
COUNTRIES = ["USA", "UK", "Canada", "Australia", "Germany", "Japan", "Other"]
FIELDS = ["Engineering", "Medical", "Business", "Arts", "Science", "Other"]
ENGLISH_LEVELS = ["Not taken", "IELTS planned", "IELTS done", "TOEFL done"]


def create_app() -> Flask:
    app = Flask(__name__)
    app.config["SECRET_KEY"] = config.FLASK_SECRET_KEY
    app.config["MAX_CONTENT_LENGTH"] = 1 * 1024 * 1024  # 1 MB
    app.config["JSON_AS_ASCII"] = False

    # Rate limiting: gentle default, tighter on the chat endpoint.
    limiter = Limiter(
        get_remote_address,
        app=app,
        default_limits=["120 per minute"],
    )

    # DB init once at import time.
    db.init_db()

    # Lazy singleton for the RAG engine — models load only on first chat call.
    _rag: Dict[str, Any] = {"engine": None}

    def get_rag() -> RAGEngine:
        if _rag["engine"] is None:
            logger.info("Instantiating RAGEngine (first request)")
            _rag["engine"] = RAGEngine()
        return _rag["engine"]

    def current_session_id() -> str | None:
        return session.get("session_id")

    def current_profile() -> Dict[str, Any] | None:
        sid = current_session_id()
        if not sid:
            return None
        rec = db.get_session(sid)
        return rec["profile"] if rec else None

    # ------------------------------------------------------------------ views

    @app.get("/")
    def index():
        return render_template(
            "index.html",
            districts=BD_DISTRICTS,
            education_levels=EDUCATION_LEVELS,
            budget_levels=BUDGET_LEVELS,
            countries=COUNTRIES,
            fields=FIELDS,
            english_levels=ENGLISH_LEVELS,
        )

    @app.post("/set_profile")
    def set_profile():
        form = request.form
        profile = {
            "district": form.get("district", "").strip(),
            "education_level": form.get("education_level", "").strip(),
            "budget_level": form.get("budget_level", "").strip(),
            "target_country": form.get("target_country", "").strip(),
            "field_of_study": form.get("field_of_study", "").strip(),
            "english_test": form.get("english_test", "").strip(),
        }
        missing = [k for k, v in profile.items() if not v]
        if missing:
            flash(f"অনুগ্রহ করে সব ঘর পূরণ করুন: {', '.join(missing)}")
            return redirect(url_for("index"))

        # Validate against allowed values.
        if profile["district"] not in BD_DISTRICTS \
                or profile["education_level"] not in EDUCATION_LEVELS \
                or profile["budget_level"] not in BUDGET_LEVELS \
                or profile["target_country"] not in COUNTRIES \
                or profile["field_of_study"] not in FIELDS \
                or profile["english_test"] not in ENGLISH_LEVELS:
            flash("অবৈধ ইনপুট পাওয়া গেছে।")
            return redirect(url_for("index"))

        sid = current_session_id()
        if sid and db.get_session(sid):
            db.update_profile(sid, profile)
        else:
            sid = db.create_session(profile)
            session["session_id"] = sid
        return redirect(url_for("chat"))

    @app.get("/chat")
    def chat():
        sid = current_session_id()
        if not sid or not db.get_session(sid):
            return redirect(url_for("index"))
        rec = db.get_session(sid)
        history = db.get_conversation_history(sid, limit=100)
        return render_template("chat.html", profile=rec["profile"], history=history)

    @app.get("/readiness")
    def readiness():
        sid = current_session_id()
        if not sid or not db.get_session(sid):
            return redirect(url_for("index"))
        profile = current_profile()
        report = readiness_report(profile)
        return render_template("readiness.html", profile=profile, report=report)

    @app.get("/api/readiness")
    def api_readiness():
        profile = current_profile()
        if not profile:
            return jsonify({"error": "session_missing"}), 401
        return jsonify(readiness_report(profile))

    @app.get("/about")
    def about():
        return render_template("about.html")

    # ------------------------------------------------------------------ APIs

    @app.post("/api/chat")
    @limiter.limit(f"{config.RATE_LIMIT_PER_MIN} per minute")
    def api_chat():
        sid = current_session_id()
        profile = current_profile()
        if not sid or not profile:
            return jsonify({"error": "session_missing"}), 401

        payload = request.get_json(silent=True) or {}
        query = (payload.get("message") or "").strip()
        if not query:
            return jsonify({"error": "empty_message"}), 400
        if len(query) > config.MAX_INPUT_CHARS:
            query = query[: config.MAX_INPUT_CHARS]

        try:
            db.save_message(sid, "user", query)
            db.touch_session(sid)
            result = get_rag().generate(query, profile)
            db.save_message(sid, "bot", result["answer"], result["sources"])
            return jsonify({
                "answer": result["answer"],
                "sources": result["sources"],
            })
        except Exception as exc:
            logger.exception("api_chat failure")
            return jsonify({
                "error": "server_error",
                "detail": type(exc).__name__,
            }), 500

    @app.get("/api/scholarships")
    def api_scholarships():
        profile = current_profile()
        if not profile:
            return jsonify({"error": "session_missing"}), 401
        return jsonify({"scholarships": scholarships_for(profile)})

    @app.get("/api/budget_estimate")
    def api_budget():
        profile = current_profile()
        if not profile:
            return jsonify({"error": "session_missing"}), 401
        return jsonify(budget_estimate(profile))

    @app.get("/api/timeline")
    def api_timeline():
        profile = current_profile()
        if not profile:
            return jsonify({"error": "session_missing"}), 401
        return jsonify(timeline_plan(profile))

    @app.post("/api/feedback")
    def api_feedback():
        sid = current_session_id()
        if not sid:
            return jsonify({"error": "session_missing"}), 401
        data = request.get_json(silent=True) or {}
        try:
            rating = int(data.get("rating", 0))
            comment = str(data.get("comment", ""))[:1000]
            db.save_feedback(sid, rating, comment)
            return jsonify({"ok": True})
        except (ValueError, TypeError) as exc:
            return jsonify({"error": "invalid_input", "detail": str(exc)}), 400

    @app.post("/api/reset")
    def api_reset():
        sid = current_session_id()
        if not sid:
            return jsonify({"error": "session_missing"}), 401
        db.clear_conversation(sid)
        return jsonify({"ok": True})

    @app.get("/api/export")
    def api_export():
        sid = current_session_id()
        if not sid:
            return redirect(url_for("index"))
        rec = db.get_session(sid)
        history = db.get_conversation_history(sid, limit=500)
        buf = io.StringIO()
        buf.write("=== Study Abroad Navigator - Chat Export ===\n\n")
        buf.write("Profile:\n")
        for k, v in (rec["profile"] if rec else {}).items():
            buf.write(f"  {k}: {v}\n")
        buf.write("\n\n=== Conversation ===\n\n")
        for msg in history:
            who = "আপনি" if msg["role"] == "user" else "নেভিগেটর"
            buf.write(f"[{msg['timestamp']}] {who}:\n{msg['message']}\n")
            if msg["sources"]:
                buf.write("সোর্স:\n")
                for s in msg["sources"]:
                    buf.write(f"  - {s.get('name','')} {s.get('url','')}\n")
            buf.write("\n")
        resp = make_response(buf.getvalue())
        resp.headers["Content-Type"] = "text/plain; charset=utf-8"
        resp.headers["Content-Disposition"] = (
            'attachment; filename="chat_history.txt"'
        )
        return resp

    @app.get("/health")
    def health():
        return jsonify({"status": "ok"})

    # ------------------------------------------------------------- error pages

    @app.errorhandler(404)
    def not_found(_e):
        return render_template("base.html", inner_error="৪০৪ - পেজ পাওয়া যায়নি"), 404

    @app.errorhandler(500)
    def server_error(_e):
        logger.exception("Unhandled 500")
        return render_template("base.html", inner_error="৫০০ - সার্ভার ত্রুটি"), 500

    @app.errorhandler(429)
    def too_many(_e):
        return jsonify({"error": "rate_limited"}), 429

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=config.PORT, debug=config.DEBUG)
