# Provenance Guard — planning.md

> Design document for the AI-content provenance service. Written before/alongside
> implementation as the spec that AI code-generation tools work against.
> Routes, thresholds, and label text below match the implementation in
> `app.py` / `detection.py` exactly.

## Contents
1. Detection signals
2. Uncertainty representation
3. Transparency label design
4. Appeals workflow
5. Anticipated edge cases
6. Architecture (diagram + narrative)
7. AI Tool Plan (M3 / M4 / M5)

---

## 1. Detection signals

The system runs **three** independent signals over the same text. Each returns an
`ai_probability` in **[0, 1]** where **higher = more AI-like**. Three signals that
fail in different ways give stronger combined evidence than any one alone.

### Signal 1 — LLM-as-judge (Groq)
- **Measures:** a global, semantic judgment of "how AI-generated does this read,"
  from a small LLM (`llama-3.3-70b-versatile`) given the text plus a fixed rubric.
  The judge also rates its *own* confidence.
- **Output:** `{ai_probability ∈ [0,1], model_confidence ∈ [0,1], rationale, available}`.
  If no API key or the call fails, `available=False` and the pipeline degrades to
  the two local signals.
- **Why it discriminates:** AI text sits in the high-likelihood region of the
  model's distribution — fluent, generic, over-explained. A judge LLM picks up
  those tells.

### Signal 2 — Stylometry (local, pure Python)
- **Measures:** vocabulary statistics. **Hapax-legomena rate** (fraction of words
  used exactly once — humans reuse fewer words, so high hapax = human) and
  **repeated-trigram density** (AI repeats n-grams more).
- **Output:** `{ai_probability ∈ [0,1], detail: {hapax_rate, ngram_repetition, word_count}}`.
  Returns a neutral 0.5 for text under 10 words (no statistical purchase).

### Signal 3 — Lexical tells + rhythm (local, pure Python)
- **Measures:** **AI-cliché phrase density** ("delve," "furthermore," "a testament
  to," "navigating the complexities," counted per 100 words) and **sentence-length
  burstiness** — the coefficient of variation (CV) of sentence word-counts. Humans
  write in uneven bursts (high CV); AI is uniform (low CV).
- **Output:** `{ai_probability ∈ [0,1], detail: {ai_tell_hits, ai_tell_density_per_100w, sentence_count, length_cv}}`.

### Combining them → one confidence score
A **confidence-weighted average** with a **vote-disagreement penalty** (full code
in `detection.py::ensemble`). Base weights: `groq 0.50 / stylometry 0.25 / lexical 0.25`.

1. **Self-confidence scaling:** Groq's effective weight =
   `0.50 × (0.3 + 0.7 × model_confidence)`. The slack it gives back is split evenly
   between the two local signals (which never abstain).
2. **Fallback:** if Groq is unavailable, the locals decide with weights `0.55 / 0.45`,
   and the blend is shrunk toward 0.5 so local-only never claims certainty.
3. **Voting / disagreement:** each signal votes AI if its probability ≥ 0.5. The
   blended estimate is pulled toward 0.5 by `(1 − 0.4 × spread)`, where `spread` is
   the max−min of the signal probabilities. Strong agreement → confident; spread →
   honest uncertainty.

The blended `ai_prob` becomes the verdict: `ai_prob ≥ 0.5 → "ai"`, else `"human"`.
The reported **confidence = P(verdict is correct) ∈ [0.5, 1.0]** — i.e. `ai_prob`
if the verdict is AI, else `1 − ai_prob`.

---

## 2. Uncertainty representation

- **What confidence means.** Confidence is the system's estimate of the probability
  that the *stated verdict* is correct, always in **[0.5, 1.0]**. A score near 0.5
  is a coin-flip; 1.0 would be certainty (never reached in practice).
- **What 0.6 means.** "We lean toward this verdict but are not sure." 0.6 falls
  **inside the uncertain band** — the system will **not** display "AI" or "human";
  it shows the *uncertain* label. We would rather abstain than mislabel.
- **Mapping raw outputs → calibrated score.** Each signal is mapped to [0,1] against
  rough human baselines (e.g. hapax ~0.55–0.75, sentence CV ~0.5–0.9 human vs
  0.2–0.4 AI). The ensemble's disagreement penalty is the calibration step: it
  actively widens uncertainty when signals conflict, so the final number is honest
  rather than overconfident.
- **Thresholds** (`detection.py::build_label`, constant `UNCERTAIN_CEILING = 0.70`):

  | Condition | Label |
  |---|---|
  | `confidence < 0.70` | **uncertain** (regardless of verdict direction) |
  | `confidence ≥ 0.70` and verdict = `ai` | **likely AI** |
  | `confidence ≥ 0.70` and verdict = `human` | **likely human** |

  `HIGH_CONFIDENCE = 0.85` is reserved for future "very high" styling; the live
  decision boundary is the 0.70 uncertain ceiling. The band under 0.70 is
  deliberately wide — the dominant risk is a false "AI" accusation.

---

## 3. Transparency label design

Three variants, written before the UI. Note every variant **hedges** ("likely,"
"may") — the system is probabilistic and the text says so. Each variant has a
`variant` key, a short `headline`, and reader-facing `label_text`.

**High-confidence AI** (`variant: "high_confidence_ai"`)
> **Likely AI-generated** — our analysis strongly indicates this content was
> produced by an AI system.

**High-confidence human** (`variant: "high_confidence_human"`)
> **Likely human-written** — our analysis found no strong signals of AI generation.

**Uncertain** (`variant: "uncertain"`)
> **Origin unclear** — our analysis was inconclusive. This content shows mixed
> signals and may be AI-assisted, edited, or borderline.

When content is submitted with a valid provenance certificate, the label gains a
`verified_human_creator: true` flag rendered as a **✓ Verified Human creator**
badge — a *creator* attestation shown separately from the *content* analysis.

---

## 4. Appeals workflow

- **Who can appeal:** anyone holding a `submission_id` — including for a
  `likely_human` result (a creator may want the AI check removed entirely). The
  appeal button appears on every label.
- **What they provide:** `POST /appeals { submission_id, reasoning }`. Both
  required; 404 if the submission is unknown, 400 if reasoning is empty.
- **What the system does on receipt:**
  1. Looks up the submission (404 if missing).
  2. Inserts a row into the `appeals` table (submission_id, created_at, reasoning).
  3. Flips the submission `status` from `final` → `under_review`.
  4. Appends an `appeal_filed` event to `audit_log` capturing the reasoning and the
     *original* verdict + confidence (so the decision is preserved even though
     status changed).
  5. Returns `{ submission_id, status: "under_review", message }`.
- **Out of scope (by design):** automated re-classification. A human reviewer
  consumes the appeal offline.
- **What a reviewer sees** (`GET /log`): the append-only audit stream — every
  `attribution_decision` (with *both/all* signal scores, weights, and votes — not
  just the combined number, so thresholds can be tuned without re-running) and
  every `appeal_filed` with the appellant's reasoning, side by side and ordered
  newest-first.

---

## 5. Anticipated edge cases

1. **Repetitive, simple-vocabulary poetry / song lyrics.** A poem with a refrain
   and a small word set produces a *low* hapax rate and *high* trigram repetition —
   stylometry reads that as AI, and the low sentence-length CV (short, even lines)
   trips the lexical burstiness signal too. Two of three local signals push AI on
   genuinely human verse. Mitigation: the wide uncertain band + the Groq judge
   (which recognizes poetic voice semantically) usually pulls the blend back to
   *uncertain* rather than a false "AI."

2. **Non-native English / grammar-checker-polished prose.** Clean, uniform,
   transition-heavy writing from a non-native speaker scores high on both
   stylometry (low variance) and lexical (transition density). **This is the
   dominant false-positive risk.** Mitigation: the disagreement penalty + the 0.70
   ceiling keep it in the uncertain band; the README documents this so creators
   understand the label.

3. **Human-edited AI text.** Text generated by AI then reworked by a human reads
   human to the local signals (bumpy edited rhythm) but may still trip the Groq
   judge — or vice-versa. By construction this lands in *uncertain*, which is the
   correct, honest outcome.

4. **Very short input (< ~40 words).** Stylometry and lexical have no statistical
   purchase and return ~0.5; the judge is guessing. The endpoint enforces a 40-char
   minimum, and short text reliably resolves to *uncertain*.

---

## Architecture

```
client
  │   POST /analyze  { content_type, content|metadata, certificate_id? }
  ▼
┌─────────────────────────────────────┐
│ app.py                              │
│  • Flask-Limiter (10/min, 100/hr)   │ ── over quota? ──► 429
│  • validate payload                 │
│  • verify_certificate(cert_id)?     │ ── valid ──► attach Verified-Human badge
└──────────────┬──────────────────────┘
               │  raw text  (or metadata dict)
               ▼
┌─────────────────────────────────────┐
│ detection.py                        │
│   Signal 1: Groq LLM judge ──────────────► Groq API
│   Signal 2: stylometry (local)      │ ◄── score + rationale
│   Signal 3: lexical/rhythm (local)  │
│   [image path] metadata signal      │
│            │                        │
│   ensemble(): weighted avg          │
│     + self-confidence scaling       │
│     + vote-disagreement penalty     │
│            │                        │
│   build_label(verdict, confidence)  │
└────────────┼────────────────────────┘
             │ { verdict, confidence, signals, label }
             ▼
┌─────────────────────────────────────┐
│ attestation.db (SQLite)             │
│   submissions ◄ INSERT (status=final)│
│   audit_log   ◄ INSERT "attribution_decision"
└────────────┬────────────────────────┘
             ▼
   JSON response { submission_id, verdict, confidence,
                   signals, transparency_label, creator_credential }

── Appeal flow ───────────────────────────────────────────────
client ─ POST /appeals { submission_id, reasoning } ─► app.py
   • lookup submission (404 if unknown) • validate reasoning (400 if empty)
   ─► appeals ◄ INSERT │ submissions ◄ UPDATE status='under_review'
                       │ audit_log ◄ INSERT "appeal_filed" (keeps original verdict)
   ─► { submission_id, status: "under_review" }
```

**Narrative.** *Submission:* a client POSTs content to `/analyze`; the rate limiter
and validator gate it, the detection pipeline runs all three signals and blends
them into one calibrated confidence + transparency label, and the decision (with
full signal breakdown) is persisted to `submissions` and `audit_log` before the
JSON response is returned. *Appeal:* a client POSTs a `submission_id` and reasoning
to `/appeals`; the system records the appeal, flips the submission to
`under_review`, and logs an `appeal_filed` event that preserves the original
verdict — re-classification is left to a human reviewer reading `GET /log`.

---

## AI Tool Plan

The implementation is generated in three milestones with an AI coding tool (Claude
Code). For each, the spec sections above are the input contract.

### M3 — Submission endpoint + first signal
- **Spec provided:** §1 Detection signals (Signal 1) + the Architecture diagram.
- **Ask the tool to generate:** the Flask app skeleton (`/analyze` route, payload
  validation, SQLite `submissions` + `audit_log` schema, `/health`) and the first
  signal function `groq_signal(text)` with graceful fallback when no API key.
- **Verify:** call `groq_signal()` directly on a handful of obviously-AI and
  obviously-human strings and confirm the JSON shape + sane scores *before* wiring
  it into the endpoint; then curl `/analyze` and confirm a row lands in the DB.

### M4 — Second signal + confidence scoring
- **Spec provided:** §1 Detection signals (Signals 2 & 3) + §2 Uncertainty
  representation + the diagram.
- **Ask the tool to generate:** the local signal functions (`stylometry_signal`,
  `lexical_signal`) and the `ensemble()` scoring logic (weighting, self-confidence
  scaling, disagreement penalty, verdict + [0.5,1.0] confidence).
- **Verify:** run clearly-AI vs clearly-human samples through `classify_content`
  and confirm scores **vary meaningfully** (AI → verdict `ai`, human → human-
  likelihood ≳ 0.6) and that disagreement widens uncertainty as designed.

### M5 — Production layer
- **Spec provided:** §3 Transparency label variants + §4 Appeals workflow + the
  diagram.
- **Ask the tool to generate:** `build_label(verdict, confidence)` returning the
  three exact variants, the `/appeals` endpoint (status change + audit logging),
  and `GET /log`.
- **Verify:** craft inputs that reach **all three** label variants
  (high-confidence AI, high-confidence human, uncertain), then file an appeal and
  confirm the submission status flips to `under_review` and an `appeal_filed` entry
  appears in `/log` with the original verdict preserved.

> Enhancement passes beyond M5 added the third signal (lexical), the provenance
> certificate, the analytics dashboard, and multi-modal image-metadata support;
> these reuse the same spec-first → generate → verify loop.
