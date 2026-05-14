from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from typing import Optional, Dict, Any, List
import os
import json
import base64
import sqlite3
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv())

DB_PATH = Path(__file__).parent / "data" / "golf_swings.db"


def get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    DB_PATH.parent.mkdir(exist_ok=True)
    conn = get_db()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_date TEXT NOT NULL,
            uploaded_at TEXT NOT NULL,
            notes TEXT,
            raw_extraction TEXT
        );
        CREATE TABLE IF NOT EXISTS session_metrics (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
            metric_name TEXT NOT NULL,
            axis_min TEXT,
            axis_max TEXT,
            avg_position REAL,
            target_center REAL,
            pct_in_target REAL,
            trend TEXT
        );
    """)
    conn.commit()
    conn.close()


init_db()

app = FastAPI(title="Golf Swing Tracker")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_ASSETS_DIR = Path(__file__).resolve().parent.parent / "frontend" / "assets"
if _ASSETS_DIR.exists():
    app.mount("/assets", StaticFiles(directory=str(_ASSETS_DIR)), name="assets")


@app.get("/")
def serve_frontend():
    path = Path(__file__).parent.parent / "frontend" / "index.html"
    if path.exists():
        return FileResponse(str(path))
    return {"message": "frontend/index.html not found"}


@app.get("/health")
def health():
    return {"status": "healthy", "service": "golf-swing-tracker"}


def extract_metrics_from_image(image_bytes: bytes, media_type: str) -> Dict[str, Any]:
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="ANTHROPIC_API_KEY not configured. Add it to backend/.env")

    try:
        import anthropic
    except ImportError:
        raise HTTPException(status_code=500, detail="anthropic package not installed. Run: pip install anthropic")

    client = anthropic.Anthropic(api_key=api_key)
    image_b64 = base64.standard_b64encode(image_bytes).decode("utf-8")

    prompt = """Analyze this Swing Coach golf app screenshot. It shows trend charts for golf swing metrics.

For each trend chart visible in the screenshot, extract:
1. The metric name (the chart title, e.g. "Hip Depth Impact")
2. The y-axis top label (the max/top direction, e.g. "Forward", "Steep")
3. The y-axis bottom label (the min/bottom direction, e.g. "Back", "Shallow")
4. The approximate average position of all orange/amber data points as a percentage: 0% = bottom of chart area, 100% = top of chart area
5. The approximate center position of the green shaded target zone as a percentage: 0% = bottom, 100% = top
6. The approximate percentage of orange dots that fall within the green zone (0-100%)
7. The overall trend direction for the most recent data (last ~20 data points): "improving" = moving toward target zone, "worsening" = moving away, "stable" = roughly constant

Return ONLY valid JSON with no markdown, no explanation:
{
  "metrics": [
    {
      "name": "Hip Depth Impact",
      "axis_max": "Forward",
      "axis_min": "Back",
      "avg_position": 65,
      "target_center": 50,
      "pct_in_target": 45,
      "trend": "stable"
    }
  ]
}"""

    response = client.messages.create(
        model="claude-opus-4-7",
        max_tokens=1024,
        messages=[{
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": media_type,
                        "data": image_b64,
                    },
                },
                {"type": "text", "text": prompt},
            ],
        }],
    )

    raw = response.content[0].text.strip()
    if raw.startswith("```"):
        lines = raw.split("\n")
        end = -1 if lines[-1].strip() == "```" else len(lines)
        raw = "\n".join(lines[1:end])

    return json.loads(raw)


@app.post("/upload-session")
async def upload_session(
    image: UploadFile = File(...),
    session_date: Optional[str] = Form(None),
    notes: Optional[str] = Form(None),
):
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    image_bytes = await image.read()
    extraction = extract_metrics_from_image(image_bytes, image.content_type)

    date_str = session_date or datetime.utcnow().strftime("%Y-%m-%d")
    uploaded_at = datetime.utcnow().isoformat()

    conn = get_db()
    try:
        cur = conn.execute(
            "INSERT INTO sessions (session_date, uploaded_at, notes, raw_extraction) VALUES (?, ?, ?, ?)",
            (date_str, uploaded_at, notes, json.dumps(extraction)),
        )
        session_id = cur.lastrowid

        for m in extraction.get("metrics", []):
            conn.execute(
                """INSERT INTO session_metrics
                   (session_id, metric_name, axis_min, axis_max, avg_position, target_center, pct_in_target, trend)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    session_id,
                    m.get("name"),
                    m.get("axis_min"),
                    m.get("axis_max"),
                    m.get("avg_position"),
                    m.get("target_center"),
                    m.get("pct_in_target"),
                    m.get("trend"),
                ),
            )
        conn.commit()
        return {"session_id": session_id, "metrics_extracted": len(extraction.get("metrics", []))}
    finally:
        conn.close()


@app.get("/sessions")
def list_sessions():
    conn = get_db()
    try:
        sessions = conn.execute(
            "SELECT id, session_date, uploaded_at, notes FROM sessions ORDER BY session_date DESC"
        ).fetchall()
        result = []
        for s in sessions:
            metrics = conn.execute(
                "SELECT metric_name, avg_position, target_center, pct_in_target, trend FROM session_metrics WHERE session_id = ?",
                (s["id"],),
            ).fetchall()
            result.append({
                "id": s["id"],
                "session_date": s["session_date"],
                "uploaded_at": s["uploaded_at"],
                "notes": s["notes"],
                "metrics": [dict(m) for m in metrics],
            })
        return result
    finally:
        conn.close()


@app.get("/trends")
def get_trends():
    conn = get_db()
    try:
        rows = conn.execute("""
            SELECT s.session_date, m.metric_name, m.axis_min, m.axis_max,
                   m.avg_position, m.target_center, m.pct_in_target, m.trend
            FROM session_metrics m
            JOIN sessions s ON s.id = m.session_id
            ORDER BY s.session_date ASC, s.id ASC
        """).fetchall()

        metrics: Dict[str, Any] = {}
        for row in rows:
            name = row["metric_name"]
            if name not in metrics:
                metrics[name] = {
                    "axis_min": row["axis_min"],
                    "axis_max": row["axis_max"],
                    "sessions": [],
                }
            metrics[name]["sessions"].append({
                "date": row["session_date"],
                "avg_position": row["avg_position"],
                "target_center": row["target_center"],
                "pct_in_target": row["pct_in_target"],
                "trend": row["trend"],
            })
        return {"metrics": metrics}
    finally:
        conn.close()


@app.delete("/sessions/{session_id}")
def delete_session(session_id: int):
    conn = get_db()
    try:
        conn.execute("DELETE FROM session_metrics WHERE session_id = ?", (session_id,))
        conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
        conn.commit()
        return {"deleted": session_id}
    finally:
        conn.close()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
