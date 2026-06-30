# Provenance Guard

A small Flask service that estimates whether content is AI-generated, issues a
"verified human" credential, and exposes an analytics dashboard. Detection runs
locally plus an optional Groq LLM judge, with results, appeals, and an
append-only audit log stored in SQLite (`attestation.db`).

## Run

Dependencies live in `.venv-sys`. The code reads `GROQ_API_KEY` from the
environment, so source `.env` first (nothing calls `load_dotenv`):

```bash
set -a; source .env; set +a          # load GROQ_API_KEY
PORT=5050 .venv-sys/bin/python app.py # 5000 is taken by macOS AirPlay
```

Then open **http://localhost:5050** (Analyze), **/verify** (earn a badge), and
**/dashboard** (analytics). Without a Groq key the pipeline still works — it
falls back to the two local signals.

---

## Feature 1 — Ensemble detection (3 signals)

Three independent signals each return an `ai_probability` in `[0,1]` (higher =
more AI-like). See `detection.py` for the implementation.

| Signal | Type | Measures |
|---|---|---|
| **groq** | LLM judge (external) | Global semantic "AI-ness" + self-reported confidence |
| **stylometry** | local | Hapax-legomena rate + repeated-trigram density |
| **lexical** | local | AI-cliché phrase density + sentence-length burstiness (CV) |

### Weighting + voting (documented)

Base weights: `groq 0.50, stylometry 0.25, lexical 0.25`. They are combined by a
**confidence-weighted average**, then adjusted by a **vote-disagreement penalty**:

1. **Groq weight is scaled by its self-confidence:**
   `eff_groq = 0.50 × (0.3 + 0.7 × model_confidence)`. The slack it gives back is
   split evenly between the two local signals (which never abstain).
2. **Fallback:** if Groq is unavailable, the locals decide with weights
   `0.55 / 0.45`, and the result is shrunk toward 0.5 so local-only never claims
   certainty.
3. **Voting / disagreement:** each signal votes AI if its probability ≥ 0.5. The
   blended estimate is pulled back toward 0.5 by `(1 − 0.4 × spread)`, where
   `spread` is the range of the signal probabilities. Three signals agreeing is
   far stronger evidence than one. The response exposes `votes` and
   `weights_used` for every decision.

Confidence is always reported as `P(verdict is correct)` in `[0.5, 1.0]`. A
result under `0.70` is labeled **uncertain** rather than asserting an origin.

---

## Feature 2 — Provenance certificate ("verified human")

A creator earns a credential through an **additional, active verification step**:
they must write an original passage live that passes our own AI detector.

1. `POST /verify-human/start {creator_name}` → returns a random writing `prompt`
   and a `challenge_id`.
2. `POST /verify-human/complete {challenge_id, response}` → the response is run
   through the full text ensemble. It must be **≥150 chars**, judged **human**,
   and clear a human-likelihood floor of **0.58** (calibrated empirically: genuine
   personal writing scores ~0.60–0.71; AI text comes back `verdict=ai`).
3. On success a certificate is issued: `PG-HUMAN-…`, **HMAC-SHA256 signed** over
   `id | creator_name | issued_at` with `PG_SECRET`. Stored in the `certificates`
   table; one-time challenges can't be replayed.

**How it's displayed:** attach `certificate_id` to any `/analyze` call. The cert
is re-verified (signature + not-revoked); if valid the response carries a
`creator_credential` block and the transparency label gains
`verified_human_creator: true`, rendered as a **✓ Verified Human creator** badge
on the content. `GET /certificates/<id>` lets anyone verify a badge independently.

> The credential attests the *creator*, not the *content* — they're shown
> separately and honestly. A verified human can still post AI text.

---

## Feature 3 — Analytics dashboard

`GET /dashboard` (HTML) renders `GET /analytics` (JSON):

- **Detection patterns** — verdict distribution (AI / human / uncertain) and
  average confidence.
- **Appeal rate** — `appeals / submissions`.
- **Additional metric** — **verified-human share** (submissions carrying a valid
  certificate) plus a content-type split (text vs. image-metadata).

---

## Feature 4 — Multi-modal support (image metadata)

`POST /analyze` accepts `content_type: "image_metadata"` with a `metadata`
object (EXIF / C2PA-style). A fourth signal, `image_metadata_signal`, evaluates:

- an explicit C2PA-style `ai_generated` / `c2pa_ai_generated` boolean
  (authoritative when present),
- AI-generator strings (Midjourney, DALL·E, Stable Diffusion, Firefly, …) in the
  software/generator/source fields,
- presence of real camera/device metadata (leans human).

If a `description` (≥40 chars) is present it's scored with the full text ensemble
and folded in (metadata weighted 0.7, caption 0.3), so an AI caption on a
stripped image still nudges the score up.

```bash
curl -X POST localhost:5050/analyze -H 'Content-Type: application/json' -d '{
  "content_type":"image_metadata",
  "metadata":{"software":"Midjourney v6","description":"A futuristic city at golden hour.","c2pa_ai_generated":true}
}'
```

---

## API summary

| Method | Path | Purpose |
|---|---|---|
| POST | `/analyze` | Analyze `text` or `image_metadata`; optional `certificate_id` |
| POST | `/verify-human/start` | Begin the human-verification challenge |
| POST | `/verify-human/complete` | Submit the challenge; issues a certificate on pass |
| GET | `/certificates/<id>` | Verify / display a credential |
| POST | `/appeals` | File an appeal against a decision |
| GET | `/analytics` | Dashboard metrics (JSON) |
| GET | `/dashboard` `/verify` `/` | Web UIs |
| GET | `/log` | Append-only audit log |
| GET | `/health` | Liveness + whether Groq is configured |

Rate limits: `/analyze` 10/min & 100/hr, `/appeals` 5/min, verification 10/min.

## Known limitation

Stylometry/lexical signals over-flag naturally uniform prose (non-native English,
legal/technical/recipe writing). That's why the **uncertain** band is wide and
high-confidence labels always hedge ("likely", never "is").
