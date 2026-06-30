import os
import json
import uuid
import hmac
import hashlib
import secrets
import sqlite3
import datetime

from flask import Flask, request, jsonify, g, render_template_string
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

from detection import (
    classify_content,
    classify_image_metadata,
    build_label,
    UNCERTAIN_CEILING,
)

DB_PATH = os.environ.get("PG_DB_PATH", "attestation.db")
# Secret used to sign provenance certificates (HMAC). Override in production.
PG_SECRET = os.environ.get("PG_SECRET", "dev-provenance-guard-secret-change-me").encode()

app = Flask(__name__)
limiter = Limiter(get_remote_address, app=app, storage_uri="memory://")


# ----------------------------------------------------------------------------
# Database helpers
# ----------------------------------------------------------------------------
def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(_exc):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def _ensure_column(db, table, column, ddl):
    """Add a column if an older DB predates it (lightweight migration)."""
    # row[1] is the column name in PRAGMA table_info (works without a row_factory).
    cols = [row[1] for row in db.execute(f"PRAGMA table_info({table})").fetchall()]
    if column not in cols:
        db.execute(f"ALTER TABLE {table} ADD COLUMN {ddl}")


def init_db():
    db = sqlite3.connect(DB_PATH)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS submissions (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at    TEXT NOT NULL,
            excerpt       TEXT NOT NULL,
            verdict       TEXT NOT NULL,
            confidence    REAL NOT NULL,
            signals_json  TEXT NOT NULL,
            label_text    TEXT NOT NULL,
            status        TEXT NOT NULL DEFAULT 'final'
        );
        CREATE TABLE IF NOT EXISTS appeals (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            submission_id INTEGER NOT NULL,
            created_at    TEXT NOT NULL,
            reasoning     TEXT NOT NULL,
            FOREIGN KEY (submission_id) REFERENCES submissions(id)
        );
        CREATE TABLE IF NOT EXISTS audit_log (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            ts            TEXT NOT NULL,
            event_type    TEXT NOT NULL,
            submission_id INTEGER,
            payload_json  TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS certificates (
            id            TEXT PRIMARY KEY,
            creator_name  TEXT NOT NULL,
            issued_at     TEXT NOT NULL,
            method        TEXT NOT NULL,
            evidence      TEXT NOT NULL,
            signature     TEXT NOT NULL,
            revoked       INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS challenges (
            id            TEXT PRIMARY KEY,
            creator_name  TEXT NOT NULL,
            created_at    TEXT NOT NULL,
            prompt        TEXT NOT NULL,
            used          INTEGER NOT NULL DEFAULT 0
        );
        -- /submit flow (UUID content_id keyed): the record an appeal flips.
        CREATE TABLE IF NOT EXISTS contents (
            content_id     TEXT PRIMARY KEY,
            creator_id     TEXT,
            created_at     TEXT NOT NULL,
            verdict        TEXT NOT NULL,
            attribution    TEXT NOT NULL,
            confidence     REAL NOT NULL,
            signals_json   TEXT NOT NULL,
            label_variant  TEXT NOT NULL,
            label_text     TEXT NOT NULL,
            status         TEXT NOT NULL DEFAULT 'classified'
        );
        """)
    # Migrate older submissions tables to carry multi-modal + credential columns.
    _ensure_column(db, "submissions", "content_type", "content_type TEXT NOT NULL DEFAULT 'text'")
    _ensure_column(db, "submissions", "certificate_id", "certificate_id TEXT")
    db.commit()
    db.close()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def log_event(db, event_type, submission_id, payload):
    db.execute(
        "INSERT INTO audit_log (ts, event_type, submission_id, payload_json) "
        "VALUES (?,?,?,?)",
        (now(), event_type, submission_id, json.dumps(payload)),
    )
    db.commit()


# ----------------------------------------------------------------------------
# Provenance certificate helpers (HMAC-signed "verified human" credential)
# ----------------------------------------------------------------------------
def _sign(cert_id, creator_name, issued_at):
    msg = f"{cert_id}|{creator_name}|{issued_at}".encode()
    return hmac.new(PG_SECRET, msg, hashlib.sha256).hexdigest()


def issue_certificate(db, creator_name, method, evidence):
    cert_id = "PG-HUMAN-" + secrets.token_hex(6).upper()
    issued_at = now()
    signature = _sign(cert_id, creator_name, issued_at)
    db.execute(
        "INSERT INTO certificates (id, creator_name, issued_at, method, evidence, signature) "
        "VALUES (?,?,?,?,?,?)",
        (cert_id, creator_name, issued_at, method, json.dumps(evidence), signature),
    )
    db.commit()
    return {
        "certificate_id": cert_id,
        "creator_name": creator_name,
        "issued_at": issued_at,
        "method": method,
        "signature": signature,
    }


def verify_certificate(db, cert_id):
    """Return a public credential dict if cert_id is valid + unrevoked, else None."""
    if not cert_id:
        return None
    row = db.execute("SELECT * FROM certificates WHERE id=?", (cert_id,)).fetchone()
    if row is None or row["revoked"]:
        return None
    expected = _sign(row["id"], row["creator_name"], row["issued_at"])
    if not hmac.compare_digest(expected, row["signature"]):
        return None
    return {
        "certificate_id": row["id"],
        "creator_name": row["creator_name"],
        "issued_at": row["issued_at"],
        "method": row["method"],
        "verified": True,
    }


# Verification gate: a challenge response must be judged human AND clear this
# human-likelihood floor. Calibrated empirically — genuine personal writing
# scores ~0.60-0.71 human-likelihood, while AI text comes back verdict="ai"
# (and is excluded by the verdict check regardless).
VERIFY_HUMAN_FLOOR = 0.58

# Writing prompts for the live human-verification challenge.
CHALLENGE_PROMPTS = [
    "Describe a small, specific memory from your childhood involving a smell or a sound.",
    "Tell us about the most frustrating thing that happened to you this week, in your own words.",
    "Describe your ideal Sunday morning in concrete, personal detail.",
    "Write about a place you know well that most people have never been to.",
    "Recount a time you changed your mind about something you used to believe.",
]


# ----------------------------------------------------------------------------
# Web UI
# ----------------------------------------------------------------------------
BASE_STYLE = """
    :root { color-scheme: light dark; }
    body { font-family: system-ui, -apple-system, sans-serif; max-width: 820px;
           margin: 36px auto; padding: 0 16px; line-height: 1.5; }
    h1 { margin-bottom: 2px; }
    .sub { color: #888; margin-top: 0; }
    nav a { margin-right: 14px; color: #2563eb; text-decoration: none; font-size: 14px; }
    textarea, input[type=text] { width: 100%; padding: 12px; font-size: 15px;
           border: 1px solid #ccc; border-radius: 8px; box-sizing: border-box;
           font-family: inherit; }
    textarea { min-height: 160px; }
    .row { display: flex; align-items: center; gap: 12px; margin: 12px 0; flex-wrap: wrap; }
    button { background: #2563eb; color: #fff; border: 0; padding: 10px 20px;
             font-size: 15px; border-radius: 8px; cursor: pointer; }
    button:disabled { opacity: .5; cursor: default; }
    .count { color: #888; font-size: 13px; }
    .label { padding: 16px; border-radius: 10px; margin-top: 16px; }
    .ai, .high_confidence_ai { background: #fee2e2; color: #7f1d1d; }
    .human, .high_confidence_human { background: #dcfce7; color: #14532d; }
    .uncertain { background: #fef9c3; color: #713f12; }
    .headline { font-weight: 700; font-size: 18px; margin-bottom: 4px; }
    .meta { color: #555; font-size: 14px; margin-top: 12px; }
    pre { background: #00000010; padding: 12px; border-radius: 8px;
          overflow-x: auto; font-size: 13px; }
    .err { color: #b91c1c; }
    .badge { display: inline-block; background: #1e3a8a; color: #fff; padding: 4px 10px;
             border-radius: 999px; font-size: 13px; font-weight: 600; margin-top: 10px; }
    label.field { font-size: 13px; color: #555; display: block; margin-top: 10px; }
    .card { border: 1px solid #2222; border-radius: 10px; padding: 16px; margin: 12px 0; }
    .bar { background: #2563eb; height: 22px; border-radius: 4px; }
    .bartrack { background: #00000012; border-radius: 4px; overflow: hidden; }
    .stat { font-size: 30px; font-weight: 700; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px,1fr)); gap: 12px; }
"""

INDEX_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Provenance Guard</title><style>""" + BASE_STYLE + """</style></head>
<body>
  <h1>Provenance Guard</h1>
  <p class="sub">Estimate whether content was AI-generated, using a 3-signal ensemble.</p>
  <nav><a href="/">Analyze</a><a href="/verify">Get Verified-Human badge</a>
       <a href="/dashboard">Analytics</a><a href="/log">Audit log</a></nav>

  <div class="row">
    <label><input type="radio" name="ct" value="text" checked> Text</label>
    <label><input type="radio" name="ct" value="image_metadata"> Image metadata</label>
  </div>

  <div id="textPane">
    <textarea id="content" placeholder="Paste at least 40 characters..."></textarea>
    <span class="count" id="count">0 chars</span>
  </div>

  <div id="metaPane" style="display:none">
    <p class="sub">Paste a JSON metadata object (EXIF / C2PA-style). Example below.</p>
    <textarea id="meta">{
  "software": "Midjourney v6",
  "description": "A sweeping vista of a futuristic city at golden hour.",
  "c2pa_ai_generated": true
}</textarea>
  </div>

  <label class="field">Provenance certificate ID (optional)</label>
  <input type="text" id="cert" placeholder="PG-HUMAN-XXXXXX">

  <div class="row"><button id="go">Analyze</button></div>
  <div id="out"></div>

<script>
  const ta = document.getElementById('content');
  const count = document.getElementById('count');
  const out = document.getElementById('out');
  ta.addEventListener('input', () => count.textContent = ta.value.length + ' chars');

  document.querySelectorAll('input[name=ct]').forEach(r => r.addEventListener('change', () => {
    const isText = document.querySelector('input[name=ct]:checked').value === 'text';
    document.getElementById('textPane').style.display = isText ? '' : 'none';
    document.getElementById('metaPane').style.display = isText ? 'none' : '';
  }));

  document.getElementById('go').addEventListener('click', async () => {
    const ct = document.querySelector('input[name=ct]:checked').value;
    const cert = document.getElementById('cert').value.trim();
    out.innerHTML = '';
    let payload = {content_type: ct};
    if (cert) payload.certificate_id = cert;
    if (ct === 'text') {
      payload.content = ta.value.trim();
      if (payload.content.length < 40) { out.innerHTML = '<p class="err">Enter at least 40 characters.</p>'; return; }
    } else {
      try { payload.metadata = JSON.parse(document.getElementById('meta').value); }
      catch (e) { out.innerHTML = '<p class="err">Metadata must be valid JSON.</p>'; return; }
    }
    const btn = document.getElementById('go');
    btn.disabled = true; btn.textContent = 'Analyzing...';
    try {
      const r = await fetch('/analyze', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(payload)});
      const d = await r.json();
      if (!r.ok) { out.innerHTML = '<p class="err">' + (d.error || 'Error') + '</p>'; return; }
      const lab = d.transparency_label;
      let badge = '';
      if (d.creator_credential && d.creator_credential.verified)
        badge = '<div class="badge">✓ Verified Human creator — ' +
                d.creator_credential.creator_name + ' (' + d.creator_credential.certificate_id + ')</div>';
      out.innerHTML =
        '<div class="label ' + lab.variant + '"><div class="headline">' + lab.headline + '</div>' +
        '<div>' + lab.label_text + '</div>' + badge + '</div>' +
        '<div class="meta">Verdict: <b>' + d.verdict + '</b> &middot; Confidence: <b>' +
        (d.confidence*100).toFixed(1) + '%</b> &middot; Type: ' + d.content_type +
        ' &middot; Submission #' + d.submission_id + '</div>' +
        '<details style="margin-top:12px"><summary>Raw signals</summary><pre>' +
        JSON.stringify(d.signals, null, 2) + '</pre></details>';
    } catch (e) { out.innerHTML = '<p class="err">Request failed: ' + e + '</p>'; }
    finally { btn.disabled = false; btn.textContent = 'Analyze'; }
  });
</script>
</body></html>"""

VERIFY_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Get Verified-Human Badge</title><style>""" + BASE_STYLE + """</style></head>
<body>
  <h1>Verified-Human Credential</h1>
  <p class="sub">Prove you're human by writing an original passage that passes our AI detector.
     Earn a signed certificate you can attach to your content.</p>
  <nav><a href="/">Analyze</a><a href="/verify">Get Verified-Human badge</a>
       <a href="/dashboard">Analytics</a></nav>

  <div class="card">
    <label class="field">Your name / handle</label>
    <input type="text" id="name" placeholder="e.g. Jane Rivera">
    <div class="row"><button id="start">Start challenge</button></div>
    <div id="challenge"></div>
  </div>
  <div id="out"></div>

<script>
  let challengeId = null;
  document.getElementById('start').addEventListener('click', async () => {
    const name = document.getElementById('name').value.trim();
    if (!name) { document.getElementById('out').innerHTML = '<p class="err">Enter a name.</p>'; return; }
    const r = await fetch('/verify-human/start', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({creator_name: name})});
    const d = await r.json();
    challengeId = d.challenge_id;
    document.getElementById('challenge').innerHTML =
      '<p><b>Prompt:</b> ' + d.prompt + '</p>' +
      '<p class="sub">' + d.instructions + '</p>' +
      '<textarea id="resp" placeholder="Write here (min 150 chars)..."></textarea>' +
      '<div class="row"><button id="submit">Submit for verification</button></div>';
    document.getElementById('submit').addEventListener('click', submitResp);
  });

  async function submitResp() {
    const out = document.getElementById('out');
    const response = document.getElementById('resp').value.trim();
    const r = await fetch('/verify-human/complete', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({challenge_id: challengeId, response})});
    const d = await r.json();
    if (!r.ok) { out.innerHTML = '<p class="err">' + (d.error||'Error') + '</p>'; return; }
    if (d.verified) {
      out.innerHTML = '<div class="label high_confidence_human"><div class="headline">✓ Verified Human</div>' +
        '<div>Certificate issued. Attach this ID when you submit content.</div>' +
        '<div class="badge">' + d.certificate.certificate_id + '</div></div>' +
        '<pre>' + JSON.stringify(d.certificate, null, 2) + '</pre>';
    } else {
      out.innerHTML = '<div class="label uncertain"><div class="headline">Not verified</div><div>' +
        d.reason + '</div></div>';
    }
  }
</script>
</body></html>"""

DASHBOARD_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Analytics</title><style>""" + BASE_STYLE + """</style></head>
<body>
  <h1>Analytics Dashboard</h1>
  <p class="sub">Detection patterns, appeal rate, and verified-human coverage.</p>
  <nav><a href="/">Analyze</a><a href="/verify">Get Verified-Human badge</a>
       <a href="/dashboard">Analytics</a><a href="/log">Audit log</a></nav>
  <div id="app">Loading...</div>
<script>
  function bar(label, value, max, suffix) {
    const pct = max ? Math.round(value / max * 100) : 0;
    return '<div style="margin:8px 0"><div class="meta">' + label + ': <b>' + value + (suffix||'') +
      '</b></div><div class="bartrack"><div class="bar" style="width:' + pct + '%"></div></div></div>';
  }
  (async () => {
    const d = await (await fetch('/analytics')).json();
    const v = d.verdict_breakdown, mx = Math.max(1, v.ai, v.human, v.uncertain);
    document.getElementById('app').innerHTML =
      '<div class="grid">' +
        '<div class="card"><div class="meta">Total submissions</div><div class="stat">' + d.total_submissions + '</div></div>' +
        '<div class="card"><div class="meta">Appeal rate</div><div class="stat">' + (d.appeal_rate*100).toFixed(1) + '%</div><div class="meta">' + d.total_appeals + ' appeals</div></div>' +
        '<div class="card"><div class="meta">Avg confidence</div><div class="stat">' + (d.avg_confidence*100).toFixed(1) + '%</div></div>' +
        '<div class="card"><div class="meta">Verified-human share</div><div class="stat">' + (d.verified_human_share*100).toFixed(1) + '%</div><div class="meta">' + d.certificates_issued + ' certs issued</div></div>' +
      '</div>' +
      '<div class="card"><h3>Verdict distribution</h3>' +
        bar('Likely AI', v.ai, mx) + bar('Likely human', v.human, mx) + bar('Uncertain', v.uncertain, mx) +
      '</div>' +
      '<div class="card"><h3>By content type</h3>' +
        bar('Text', d.by_content_type.text||0, d.total_submissions) +
        bar('Image metadata', d.by_content_type.image_metadata||0, d.total_submissions) +
      '</div>';
  })();
</script>
</body></html>"""


@app.route("/", methods=["GET"])
def index():
    return render_template_string(INDEX_HTML)


@app.route("/verify", methods=["GET"])
def verify_page():
    return render_template_string(VERIFY_HTML)


@app.route("/dashboard", methods=["GET"])
def dashboard_page():
    return render_template_string(DASHBOARD_HTML)


# ----------------------------------------------------------------------------
# Submission route: full-ensemble attribution + transparency label + structured log
# ----------------------------------------------------------------------------
# Attribution is kept consistent with the transparency label: anything under the
# uncertain ceiling reports "uncertain" rather than asserting an origin (the
# project's bias toward abstaining over a false accusation).
def attribution_from_result(verdict, confidence):
    if confidence < UNCERTAIN_CEILING:
        return "uncertain"
    return "likely_ai" if verdict == "ai" else "likely_human"


# Rate limit: a real writer iterates on their own work in short bursts but rarely
# submits more than a handful of pieces a day, so 10/min absorbs editing-and-
# resubmitting while 100/day caps a script from flooding the classifier. See README.
@app.route("/submit", methods=["POST"])
@limiter.limit("10 per minute; 100 per day")
def submit():
    body = request.get_json(silent=True) or {}
    text = (body.get("text") or "").strip()
    creator_id = (body.get("creator_id") or "").strip() or None
    if not text:
        return jsonify({"error": "Field 'text' is required."}), 400
    if len(text) < 40:
        return jsonify({"error": "Content too short (min 40 chars)."}), 400
    if len(text) > 20000:
        return jsonify({"error": "Content too long (max 20000 chars)."}), 400

    content_id = str(uuid.uuid4())

    # Run all three signals and blend them into one calibrated confidence.
    result = classify_content(text)
    verdict = result["verdict"]
    confidence = result["confidence"]
    signals = result["signals"]

    # Individual signal scores, surfaced so the log/threshold-tuning never needs
    # to re-run the pipeline. (groq == signal 1's llm_score, kept under that name.)
    signal_scores = {
        "groq": signals["groq"]["ai_probability"],
        "stylometry": signals["stylometry"]["ai_probability"],
        "lexical": signals["lexical"]["ai_probability"],
    }

    # Transparency label: one of three variants, driven entirely by confidence.
    label = build_label(verdict, confidence)
    attribution = attribution_from_result(verdict, confidence)

    db = get_db()
    db.execute(
        "INSERT INTO contents "
        "(content_id, creator_id, created_at, verdict, attribution, confidence, "
        " signals_json, label_variant, label_text, status) "
        "VALUES (?,?,?,?,?,?,?,?,?,?)",
        (
            content_id, creator_id, now(), verdict, attribution, confidence,
            json.dumps(signals), label["variant"], label["label_text"], "classified",
        ),
    )
    db.commit()

    log_event(
        db,
        "submission",
        None,
        {
            "content_id": content_id,
            "creator_id": creator_id,
            "timestamp": now(),
            "attribution": attribution,
            "confidence": confidence,
            "llm_score": signal_scores["groq"],
            "signal_scores": signal_scores,
            "label_variant": label["variant"],
            "appeal_filed": False,
            "status": "classified",
        },
    )

    return jsonify(
        {
            "content_id": content_id,
            "creator_id": creator_id,
            "attribution": attribution,
            "confidence": confidence,
            "label": label,
            "signal_scores": signal_scores,
            "signals": signals,
            "status": "classified",
        }
    )


# ----------------------------------------------------------------------------
# Appeal route: flip a /submit content to "under_review" + log the appeal
# ----------------------------------------------------------------------------
@app.route("/appeal", methods=["POST"])
@limiter.limit("5 per minute; 50 per day")
def appeal():
    body = request.get_json(silent=True) or {}
    content_id = (body.get("content_id") or "").strip()
    creator_reasoning = (body.get("creator_reasoning") or "").strip()
    if not content_id or not creator_reasoning:
        return jsonify({"error": "'content_id' and 'creator_reasoning' are required."}), 400

    db = get_db()
    row = db.execute("SELECT * FROM contents WHERE content_id=?", (content_id,)).fetchone()
    if row is None:
        return jsonify({"error": "content_id not found."}), 404

    db.execute(
        "UPDATE contents SET status='under_review' WHERE content_id=?", (content_id,)
    )
    db.commit()

    # Log the appeal alongside the *original* classification decision, so the audit
    # trail preserves what was decided even though the status has now changed.
    log_event(
        db,
        "appeal_filed",
        None,
        {
            "content_id": content_id,
            "creator_id": row["creator_id"],
            "timestamp": now(),
            "appeal_filed": True,
            "appeal_reasoning": creator_reasoning,
            "status": "under_review",
            "original_attribution": row["attribution"],
            "original_confidence": row["confidence"],
            "original_label_variant": row["label_variant"],
        },
    )

    return jsonify(
        {
            "content_id": content_id,
            "status": "under_review",
            "appeal_reasoning": creator_reasoning,
            "message": "Appeal received. The classification is now under review.",
        }
    )


# ----------------------------------------------------------------------------
# Core analysis route (multi-modal)
# ----------------------------------------------------------------------------
@app.route("/analyze", methods=["POST"])
@limiter.limit("10 per minute; 100 per hour")
def analyze():
    body = request.get_json(silent=True) or {}
    content_type = body.get("content_type", "text")
    certificate_id = (body.get("certificate_id") or "").strip() or None

    if content_type == "image_metadata":
        meta = body.get("metadata")
        if isinstance(meta, str):
            try:
                meta = json.loads(meta)
            except ValueError:
                return jsonify({"error": "metadata must be a JSON object."}), 400
        if not isinstance(meta, dict):
            return jsonify({"error": "Field 'metadata' (object) is required for image_metadata."}), 400
        description = str(meta.get("description", "")).strip()
        has_provenance = any(
            str(meta.get(k, "")).strip()
            for k in ("software", "creator_tool", "generator", "tool")
        ) or ("c2pa_ai_generated" in meta) or ("ai_generated" in meta)
        if len(description) < 20 and not has_provenance:
            return jsonify({"error": "Provide a description (min 20 chars) or provenance/software fields."}), 400
        result = classify_image_metadata(meta)
        excerpt = (description or json.dumps(meta))[:200]
    else:
        content_type = "text"
        content = (body.get("content") or "").strip()
        if not content:
            return jsonify({"error": "Field 'content' is required."}), 400
        if len(content) < 40:
            return jsonify({"error": "Content too short (min 40 chars)."}), 400
        if len(content) > 20000:
            return jsonify({"error": "Content too long (max 20000 chars)."}), 400
        result = classify_content(content)
        excerpt = content[:200]

    label = build_label(result["verdict"], result["confidence"])

    db = get_db()
    credential = verify_certificate(db, certificate_id)
    if credential:
        label = dict(label)
        label["verified_human_creator"] = True

    cur = db.execute(
        "INSERT INTO submissions "
        "(created_at, excerpt, verdict, confidence, signals_json, label_text, status, "
        " content_type, certificate_id) "
        "VALUES (?,?,?,?,?,?,?,?,?)",
        (
            now(),
            excerpt,
            result["verdict"],
            result["confidence"],
            json.dumps(result["signals"]),
            label["label_text"],
            "final",
            content_type,
            credential["certificate_id"] if credential else None,
        ),
    )
    db.commit()
    submission_id = cur.lastrowid

    log_event(
        db,
        "attribution_decision",
        submission_id,
        {
            "content_type": content_type,
            "verdict": result["verdict"],
            "confidence": result["confidence"],
            "signals": result["signals"],
            "label_variant": label["variant"],
            "verified_human_creator": bool(credential),
        },
    )

    return jsonify(
        {
            "submission_id": submission_id,
            "content_type": content_type,
            "verdict": result["verdict"],
            "confidence": result["confidence"],
            "signals": result["signals"],
            "transparency_label": label,
            "creator_credential": credential,
        }
    )


# ----------------------------------------------------------------------------
# Verified-human credential issuance
# ----------------------------------------------------------------------------
@app.route("/verify-human/start", methods=["POST"])
@limiter.limit("10 per minute")
def verify_human_start():
    body = request.get_json(silent=True) or {}
    creator_name = (body.get("creator_name") or "").strip()
    if not creator_name:
        return jsonify({"error": "'creator_name' is required."}), 400

    # Deterministic-but-varied prompt pick without Math.random reliance.
    prompt = secrets.choice(CHALLENGE_PROMPTS)
    challenge_id = "CHAL-" + secrets.token_hex(6)
    db = get_db()
    db.execute(
        "INSERT INTO challenges (id, creator_name, created_at, prompt, used) VALUES (?,?,?,?,0)",
        (challenge_id, creator_name, now(), prompt),
    )
    db.commit()
    return jsonify(
        {
            "challenge_id": challenge_id,
            "prompt": prompt,
            "instructions": (
                "Write an original response of at least 150 characters in one sitting. "
                "Your text must read convincingly human (our detector scores it). "
                "Do not paste AI-generated text."
            ),
        }
    )


@app.route("/verify-human/complete", methods=["POST"])
@limiter.limit("10 per minute")
def verify_human_complete():
    body = request.get_json(silent=True) or {}
    challenge_id = (body.get("challenge_id") or "").strip()
    response = (body.get("response") or "").strip()
    if not challenge_id or not response:
        return jsonify({"error": "'challenge_id' and 'response' are required."}), 400

    db = get_db()
    chal = db.execute("SELECT * FROM challenges WHERE id=?", (challenge_id,)).fetchone()
    if chal is None:
        return jsonify({"error": "challenge_id not found."}), 404
    if chal["used"]:
        return jsonify({"error": "This challenge was already used."}), 400

    db.execute("UPDATE challenges SET used=1 WHERE id=?", (challenge_id,))
    db.commit()

    if len(response) < 150:
        return jsonify({"verified": False, "reason": "Response too short (min 150 chars)."})

    # The verification step: the response must read convincingly human.
    result = classify_content(response)
    human_conf = result["confidence"] if result["verdict"] == "human" else 1.0 - result["confidence"]
    passes = result["verdict"] == "human" and human_conf >= VERIFY_HUMAN_FLOOR

    log_event(
        db, "verification_attempt", None,
        {"creator_name": chal["creator_name"], "verdict": result["verdict"],
         "confidence": result["confidence"], "passed": passes},
    )

    if not passes:
        return jsonify(
            {
                "verified": False,
                "reason": (
                    "Your response did not read convincingly human "
                    f"(verdict={result['verdict']}, human-likelihood={human_conf:.2f}). "
                    "Try again with original, personal writing."
                ),
                "detection": {"verdict": result["verdict"], "confidence": result["confidence"]},
            }
        )

    cert = issue_certificate(
        db,
        chal["creator_name"],
        method="live_writing_challenge",
        evidence={"challenge_id": challenge_id, "human_likelihood": round(human_conf, 4),
                  "prompt": chal["prompt"]},
    )
    log_event(db, "certificate_issued", None,
              {"certificate_id": cert["certificate_id"], "creator_name": chal["creator_name"]})
    return jsonify({"verified": True, "certificate": cert})


@app.route("/certificates/<cert_id>", methods=["GET"])
def get_certificate(cert_id):
    db = get_db()
    credential = verify_certificate(db, cert_id)
    if not credential:
        return jsonify({"error": "Certificate not found, revoked, or invalid signature."}), 404
    return jsonify(credential)


# ----------------------------------------------------------------------------
# Appeals
# ----------------------------------------------------------------------------
@app.route("/appeals", methods=["POST"])
@limiter.limit("5 per minute")
def appeals():
    body = request.get_json(silent=True) or {}
    submission_id = body.get("submission_id")
    reasoning = (body.get("reasoning") or "").strip()

    if not submission_id or not reasoning:
        return jsonify({"error": "'submission_id' and 'reasoning' are required."}), 400

    db = get_db()
    row = db.execute(
        "SELECT * FROM submissions WHERE id=?", (submission_id,)
    ).fetchone()
    if row is None:
        return jsonify({"error": "submission_id not found."}), 404

    db.execute(
        "INSERT INTO appeals (submission_id, created_at, reasoning) VALUES (?,?,?)",
        (submission_id, now(), reasoning),
    )
    db.execute(
        "UPDATE submissions SET status='under_review' WHERE id=?", (submission_id,)
    )
    db.commit()

    log_event(
        db,
        "appeal_filed",
        submission_id,
        {
            "reasoning": reasoning,
            "original_verdict": row["verdict"],
            "original_confidence": row["confidence"],
            "new_status": "under_review",
        },
    )

    return jsonify(
        {
            "submission_id": submission_id,
            "status": "under_review",
            "message": "Appeal logged. The classification is now under review.",
        }
    )


# ----------------------------------------------------------------------------
# Analytics
# ----------------------------------------------------------------------------
@app.route("/analytics", methods=["GET"])
def analytics():
    db = get_db()
    rows = db.execute(
        "SELECT verdict, confidence, content_type, certificate_id FROM submissions"
    ).fetchall()
    total = len(rows)

    breakdown = {"ai": 0, "human": 0, "uncertain": 0}
    by_type = {"text": 0, "image_metadata": 0}
    conf_sum = 0.0
    verified = 0
    for r in rows:
        conf_sum += r["confidence"]
        if r["confidence"] < UNCERTAIN_CEILING:
            breakdown["uncertain"] += 1
        else:
            breakdown[r["verdict"]] = breakdown.get(r["verdict"], 0) + 1
        by_type[r["content_type"]] = by_type.get(r["content_type"], 0) + 1
        if r["certificate_id"]:
            verified += 1

    total_appeals = db.execute("SELECT COUNT(*) AS c FROM appeals").fetchone()["c"]
    certs_issued = db.execute("SELECT COUNT(*) AS c FROM certificates").fetchone()["c"]

    return jsonify(
        {
            "total_submissions": total,
            "verdict_breakdown": breakdown,
            "avg_confidence": round(conf_sum / total, 4) if total else 0.0,
            "total_appeals": total_appeals,
            "appeal_rate": round(total_appeals / total, 4) if total else 0.0,
            "by_content_type": by_type,
            # Additional metric of our choosing: verified-human coverage.
            "verified_human_share": round(verified / total, 4) if total else 0.0,
            "certificates_issued": certs_issued,
        }
    )


def get_log(limit=100):
    """Return the most recent audit entries, newest-first, as flat dicts.

    Each event's structured payload is merged to the top level so a `/submit`
    entry reads exactly like the documented shape (content_id, creator_id,
    timestamp, attribution, confidence, llm_score, status), with `event_type`
    and the row timestamp folded in.
    """
    db = get_db()
    rows = db.execute(
        "SELECT ts, event_type, submission_id, payload_json "
        "FROM audit_log ORDER BY id DESC LIMIT ?",
        (limit,),
    ).fetchall()
    entries = []
    for r in rows:
        payload = json.loads(r["payload_json"])
        entry = {"event_type": r["event_type"], "timestamp": r["ts"]}
        if r["submission_id"] is not None:
            entry["submission_id"] = r["submission_id"]
        entry.update(payload)  # payload's own timestamp (if any) wins — same value
        entries.append(entry)
    return entries


@app.route("/log", methods=["GET"])
def view_log():
    return jsonify({"entries": get_log()})


@app.route("/health", methods=["GET"])
def health():
    return jsonify(
        {"status": "ok", "groq_configured": bool(os.environ.get("GROQ_API_KEY"))}
    )


@app.errorhandler(429)
def ratelimit_handler(e):
    return jsonify({"error": "Rate limit exceeded.", "detail": str(e.description)}), 429


if __name__ == "__main__":
    init_db()
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=True)
