import os
import re
import json
import math

# --- Thresholds (the only config the project needs) -------------------------
HIGH_CONFIDENCE = 0.85  # at/above -> high-confidence label
UNCERTAIN_CEILING = 0.70  # below this (and above the human mirror) -> uncertain
GROQ_MODEL = "llama-3.3-70b-versatile"

# ============================================================================
# Ensemble weighting (documented)
# ============================================================================
# Provenance Guard blends THREE independent signals. Each returns an
# `ai_probability` in [0,1] (higher == more AI-like). They are combined by a
# CONFIDENCE-WEIGHTED AVERAGE, then adjusted by a VOTE-DISAGREEMENT penalty.
#
#   Signal          Base weight   Measures
#   --------------  -----------   -----------------------------------------
#   groq (LLM)      0.50          Global semantic "AI-ness" judgment
#   stylometry      0.25          Vocabulary statistics (hapax, n-gram reuse)
#   lexical         0.25          AI cliché density + sentence burstiness
#
# Weighting rules:
#   1. Groq's effective weight is scaled by its self-reported model_confidence:
#        eff_groq = BASE_GROQ * (0.3 + 0.7 * model_confidence)
#      An unsure judge contributes less; the freed weight is redistributed to
#      the two local signals (which never abstain).
#   2. If Groq is unavailable (no key / API error) the two local signals carry
#      the decision, re-normalised to weights 0.55 (stylometry) / 0.45 (lexical),
#      and the final confidence is capped so local-only never claims certainty.
#   3. VOTING: each signal casts a vote (ai if its prob >= 0.5). The spread
#      between the highest and lowest probability is a disagreement measure; the
#      blended estimate is pulled back toward 0.5 by (1 - 0.4 * spread). Three
#      signals agreeing is much stronger evidence than any one alone.
BASE_WEIGHTS = {"groq": 0.50, "stylometry": 0.25, "lexical": 0.25}

# AI "tell" phrases — connective tissue and clichés that LLMs reach for far
# more often than human writers. Density is measured per 100 words.
AI_TELL_PHRASES = [
    "delve", "tapestry", "navigating the complexities", "in conclusion",
    "it's important to note", "it is important to note", "a testament to",
    "in today's fast-paced", "when it comes to", "plays a crucial role",
    "plays a significant role", "rich tapestry", "underscores", "furthermore",
    "moreover", "firstly", "in summary", "leverage", "seamless", "seamlessly",
    "realm of", "landscape of", "ever-evolving", "ever-changing",
    "it is worth noting", "on the other hand", "in essence", "notably",
    "a multitude of", "foster", "garnered", "pivotal", "crucial",
]


# ============================================================================
# Signal 2: Stylometry (pure Python, no external libraries)
# ============================================================================
def stylometry_signal(text):
    """Return {'ai_probability', 'detail'} from surface text statistics.

    Intuition:
      - Humans reuse few words -> HIGH hapax rate (words used exactly once).
        AI text is smoother and more repetitive -> LOWER hapax rate.
      - AI text repeats trigrams more often -> HIGH n-gram repetition.
    Both are mapped so that a higher score == more AI-like.
    """
    words = re.findall(r"[a-zA-Z']+", text.lower())
    n = len(words)
    if n < 10:
        return {"ai_probability": 0.5, "detail": {"reason": "too short for stylometry"}}

    # Hapax legomena rate: fraction of words that appear exactly once.
    counts = {}
    for w in words:
        counts[w] = counts.get(w, 0) + 1
    hapax = sum(1 for c in counts.values() if c == 1)
    hapax_rate = hapax / n

    # Repeated-trigram density: fraction of trigrams that are not unique.
    trigrams = [tuple(words[i : i + 3]) for i in range(n - 2)]
    tri_counts = {}
    for t in trigrams:
        tri_counts[t] = tri_counts.get(t, 0) + 1
    repeated = sum(c for c in tri_counts.values() if c > 1)
    ngram_repetition = repeated / len(trigrams) if trigrams else 0.0

    # Map each to an AI-likelihood in [0,1]. Constants are rough human baselines.
    # Low hapax_rate -> AI-like. Typical human prose sits ~0.55-0.75.
    hapax_ai = _clamp((0.65 - hapax_rate) / 0.45 + 0.5)
    # High repetition -> AI-like. Human prose is usually near 0.
    repeat_ai = _clamp(ngram_repetition / 0.20 * 0.5 + 0.5 if ngram_repetition else 0.4)

    ai_probability = _clamp(0.6 * hapax_ai + 0.4 * repeat_ai)
    return {
        "ai_probability": round(ai_probability, 4),
        "detail": {
            "hapax_rate": round(hapax_rate, 4),
            "ngram_repetition": round(ngram_repetition, 4),
            "word_count": n,
        },
    }


# ============================================================================
# Signal 3: Lexical tells + sentence burstiness (pure Python)
# ============================================================================
def lexical_signal(text):
    """Return {'ai_probability', 'detail'} from cliché density + rhythm.

    Two complementary local measurements, both mapped so higher == more AI-like:
      - AI-tell phrase density: LLMs over-use a stable set of connectives and
        clichés ("delve", "furthermore", "a testament to"). Counted per 100 words.
      - Sentence-length burstiness: humans write in uneven bursts (high variance
        in sentence length); AI tends toward uniform, even cadence. We use the
        coefficient of variation (CV = stdev/mean) of sentence word-counts; LOW
        CV -> AI-like.
    """
    words = re.findall(r"[a-zA-Z']+", text.lower())
    n = len(words)
    if n < 10:
        return {"ai_probability": 0.5, "detail": {"reason": "too short for lexical"}}

    # --- AI-tell phrase density (matches per 100 words) ---
    low = text.lower()
    tell_hits = sum(low.count(p) for p in AI_TELL_PHRASES)
    tell_density = tell_hits / n * 100.0
    # 0 hits -> ~0.4 (mildly human), ~3+ per 100 words -> saturates AI-like.
    tell_ai = _clamp(0.4 + tell_density / 3.0 * 0.55)

    # --- Sentence-length burstiness ---
    sentences = [s for s in re.split(r"[.!?]+", text) if s.strip()]
    lengths = [len(re.findall(r"[a-zA-Z']+", s)) for s in sentences]
    lengths = [l for l in lengths if l > 0]
    if len(lengths) >= 3:
        mean = sum(lengths) / len(lengths)
        var = sum((l - mean) ** 2 for l in lengths) / len(lengths)
        cv = (math.sqrt(var) / mean) if mean else 0.0
        # Human prose CV ~0.5-0.9; AI ~0.2-0.4. Low CV -> AI-like.
        burst_ai = _clamp((0.55 - cv) / 0.45 + 0.5)
    else:
        cv = None
        burst_ai = 0.5  # not enough sentences to judge rhythm

    ai_probability = _clamp(0.5 * tell_ai + 0.5 * burst_ai)
    return {
        "ai_probability": round(ai_probability, 4),
        "detail": {
            "ai_tell_hits": tell_hits,
            "ai_tell_density_per_100w": round(tell_density, 3),
            "sentence_count": len(lengths),
            "length_cv": round(cv, 4) if cv is not None else None,
        },
    }


# ============================================================================
# Signal 1: Groq LLM judge (with graceful fallback)
# ============================================================================
def groq_signal(text):
    """Return {'ai_probability', 'model_confidence', 'rationale', 'available'}.

    Asks the LLM to judge AI-vs-human AND rate its own confidence. If no API key
    or the call fails, returns available=False so the pipeline falls back to
    the local signals alone without crashing.
    """
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        return _groq_unavailable("no GROQ_API_KEY set")

    try:
        from groq import Groq
    except ImportError:
        return _groq_unavailable("groq package not installed")

    prompt = (
        "You are a forensic text analyst. Judge whether the text below was "
        "written by an AI language model or by a human.\n"
        "Respond with ONLY a JSON object, no prose, no markdown:\n"
        '{"ai_probability": <0..1>, "model_confidence": <0..1>, '
        '"rationale": "<one short sentence>"}\n'
        "ai_probability is how likely it is AI-written. model_confidence is how "
        "sure YOU are of that judgment (low if the text is ambiguous).\n\n"
        f"TEXT:\n{text}"
    )

    try:
        client = Groq(api_key=api_key)
        resp = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=200,
        )
        raw = resp.choices[0].message.content.strip()
        raw = re.sub(r"^```(json)?|```$", "", raw, flags=re.MULTILINE).strip()
        data = json.loads(raw)
        return {
            "ai_probability": _clamp(float(data.get("ai_probability", 0.5))),
            "model_confidence": _clamp(float(data.get("model_confidence", 0.5))),
            "rationale": str(data.get("rationale", ""))[:300],
            "available": True,
        }
    except Exception as e:  # network, parse, or API error -> fall back
        return _groq_unavailable(f"groq call failed: {type(e).__name__}")


def _groq_unavailable(reason):
    return {
        "ai_probability": 0.5,
        "model_confidence": 0.0,
        "rationale": reason,
        "available": False,
    }


# ============================================================================
# Ensemble: combine three signals into one calibrated confidence
# ============================================================================
def ensemble(groq, stylo, lexical):
    """Combine three signals -> {'verdict', 'confidence', 'reason', 'votes'}.

    confidence is always reported as P(verdict is correct) in [0.5, 1.0].
    See the BASE_WEIGHTS block at the top of this module for the full policy.
    """
    g_ai, s_ai, l_ai = groq["ai_probability"], stylo["ai_probability"], lexical["ai_probability"]

    if groq["available"]:
        mc = groq["model_confidence"]
        # Rule 1: scale groq's weight by its self-confidence, redistribute slack.
        eff_groq = BASE_WEIGHTS["groq"] * (0.3 + 0.7 * mc)
        slack = BASE_WEIGHTS["groq"] - eff_groq  # weight groq "gave back"
        w_g = eff_groq
        w_s = BASE_WEIGHTS["stylometry"] + slack * 0.5
        w_l = BASE_WEIGHTS["lexical"] + slack * 0.5
        total = w_g + w_s + w_l
        ai_prob = (w_g * g_ai + w_s * s_ai + w_l * l_ai) / total
        weights_used = {"groq": round(w_g, 3), "stylometry": round(w_s, 3), "lexical": round(w_l, 3)}
    else:
        # Rule 2: local-only fallback, never let it claim certainty.
        w_s, w_l = 0.55, 0.45
        ai_prob = w_s * s_ai + w_l * l_ai
        ai_prob = 0.5 + (ai_prob - 0.5) * 0.7  # shrink toward 0.5
        weights_used = {"groq": 0.0, "stylometry": w_s, "lexical": w_l}

    # Rule 3: voting + disagreement penalty.
    probs = [g_ai, s_ai, l_ai] if groq["available"] else [s_ai, l_ai]
    votes_ai = sum(1 for p in probs if p >= 0.5)
    spread = max(probs) - min(probs)
    ai_prob = 0.5 + (ai_prob - 0.5) * (1.0 - 0.4 * spread)

    ai_prob = _clamp(ai_prob)
    if ai_prob >= 0.5:
        verdict, confidence = "ai", ai_prob
    else:
        verdict, confidence = "human", 1.0 - ai_prob

    reason = (
        f"groq={g_ai:.2f}({'conf %.2f' % groq['model_confidence'] if groq['available'] else 'n/a'}) "
        f"stylo={s_ai:.2f} lexical={l_ai:.2f} | votes_ai={votes_ai}/{len(probs)} spread={spread:.2f}"
    )
    return {
        "verdict": verdict,
        "confidence": round(confidence, 4),
        "reason": reason,
        "votes": {"ai": votes_ai, "total": len(probs)},
        "weights_used": weights_used,
    }


# ============================================================================
# Signal 4: Image / asset metadata (multi-modal)
# ============================================================================
# Known AI image generators. A match in any provenance/software field is strong
# evidence the asset is AI-generated.
AI_GENERATOR_PATTERNS = [
    "midjourney", "dall-e", "dall e", "dalle", "stable diffusion", "sdxl",
    "stable-diffusion", "firefly", "adobe firefly", "imagen", "flux",
    "leonardo.ai", "leonardo ai", "ideogram", "nightcafe", "craiyon",
    "runway", "gen-2", "gen-3", "comfyui", "automatic1111", "novelai",
    "generated by", "ai-generated", "ai generated", "synthesized", "gan",
]
# Fields that a real camera/scanner would populate; their ABSENCE leans AI.
CAMERA_FIELDS = ["camera_make", "camera_model", "make", "model", "lens", "device", "iso", "exposure"]


def image_metadata_signal(meta):
    """Return {'ai_probability', 'detail'} from structured asset metadata.

    `meta` is a dict of provenance/EXIF-like fields. We look for:
      - AI-generator strings in software/creator_tool/generator fields (strong AI)
      - an explicit C2PA-style `ai_generated` boolean (authoritative if present)
      - presence of real camera/device metadata (leans human)
    """
    detail = {}
    score = 0.5  # neutral prior

    # 1) Authoritative C2PA-style flag, if the asset carries one.
    c2pa = meta.get("c2pa_ai_generated")
    if c2pa is None:
        c2pa = meta.get("ai_generated")
    if isinstance(c2pa, bool):
        detail["c2pa_ai_generated"] = c2pa
        return {
            "ai_probability": 0.97 if c2pa else 0.05,
            "detail": detail,
        }

    # 2) Scan free-text provenance fields for generator names.
    blob = " ".join(
        str(meta.get(k, ""))
        for k in ("software", "creator_tool", "generator", "tool", "source", "description")
    ).lower()
    gen_hits = [p for p in AI_GENERATOR_PATTERNS if p in blob]
    if gen_hits:
        detail["ai_generator_match"] = gen_hits
        score = 0.93

    # 3) Camera/device metadata presence -> leans human.
    cam_present = [f for f in CAMERA_FIELDS if str(meta.get(f, "")).strip()]
    detail["camera_fields_present"] = cam_present
    if cam_present and not gen_hits:
        score = 0.20
    elif not cam_present and not gen_hits:
        score = 0.60  # no camera trail, no generator name -> mildly suspicious

    return {"ai_probability": round(_clamp(score), 4), "detail": detail}


# ============================================================================
# Transparency labels: three variants
# ============================================================================
def build_label(verdict, confidence):
    """Map (verdict, confidence) -> reader-facing label dict."""
    if confidence < UNCERTAIN_CEILING:
        return {
            "variant": "uncertain",
            "headline": "Origin unclear",
            "label_text": (
                "Origin unclear — our analysis was inconclusive. This content "
                "shows mixed signals and may be AI-assisted, edited, or borderline."
            ),
        }
    if verdict == "ai":
        return {
            "variant": "high_confidence_ai",
            "headline": "Likely AI-generated",
            "label_text": (
                "Likely AI-generated — our analysis strongly indicates this "
                "content was produced by an AI system."
            ),
        }
    return {
        "variant": "high_confidence_human",
        "headline": "Likely human-written",
        "label_text": (
            "Likely human-written — our analysis found no strong signals of "
            "AI generation."
        ),
    }


# ============================================================================
# Public entry points used by app.py
# ============================================================================
def classify_content(text):
    """Run all three text signals, ensemble them, attach raw data for the log."""
    groq = groq_signal(text)
    stylo = stylometry_signal(text)
    lexical = lexical_signal(text)
    blended = ensemble(groq, stylo, lexical)
    return {
        "content_type": "text",
        "verdict": blended["verdict"],
        "confidence": blended["confidence"],
        "signals": {
            "groq": groq,
            "stylometry": stylo,
            "lexical": lexical,
            "votes": blended["votes"],
            "weights_used": blended["weights_used"],
            "blend_reason": blended["reason"],
        },
    }


def classify_image_metadata(meta):
    """Multi-modal path: blend the metadata signal with the text ensemble run
    on the asset's description (if any).

    `meta` is a dict. The metadata signal is treated as a fourth, heavily
    weighted input (it is the most direct provenance evidence for media). If a
    description is present it is scored with the full text ensemble and folded in.
    """
    md = image_metadata_signal(meta)
    description = str(meta.get("description", "")).strip()

    if len(description) >= 40:
        groq = groq_signal(description)
        stylo = stylometry_signal(description)
        lexical = lexical_signal(description)
        text_blend = ensemble(groq, stylo, lexical)
        text_ai = text_blend["confidence"] if text_blend["verdict"] == "ai" else 1.0 - text_blend["confidence"]
        text_signals = {
            "groq": groq, "stylometry": stylo, "lexical": lexical,
            "votes": text_blend["votes"], "blend_reason": text_blend["reason"],
        }
        # Metadata dominates for media provenance (0.7) but the caption text
        # contributes (0.3) so an AI caption on a stripped image still nudges up.
        ai_prob = 0.7 * md["ai_probability"] + 0.3 * text_ai
        reason = f"metadata={md['ai_probability']:.2f} (w0.7) + caption={text_ai:.2f} (w0.3)"
    else:
        ai_prob = md["ai_probability"]
        text_signals = {"note": "no description (>=40 chars) to analyze"}
        reason = f"metadata only={md['ai_probability']:.2f}"

    ai_prob = _clamp(ai_prob)
    if ai_prob >= 0.5:
        verdict, confidence = "ai", ai_prob
    else:
        verdict, confidence = "human", 1.0 - ai_prob

    return {
        "content_type": "image_metadata",
        "verdict": verdict,
        "confidence": round(confidence, 4),
        "signals": {
            "metadata": md,
            "caption_text": text_signals,
            "blend_reason": reason,
        },
    }


def _clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


if __name__ == "__main__":
    # Quick manual check (runs without a Groq key via fallback).
    sample = (
        "The morning fog clung to the harbor like a stubborn memory. I watched "
        "the boats creak against their moorings, half-expecting my father's "
        "silhouette on the dock, though he had been gone three winters now."
    )
    result = classify_content(sample)
    print(json.dumps(result, indent=2))
    print(build_label(result["verdict"], result["confidence"])["label_text"])

    print("\n--- image metadata sample ---")
    img = classify_image_metadata({
        "software": "Midjourney v6",
        "description": "A sweeping vista of a futuristic city at golden hour.",
    })
    print(json.dumps(img, indent=2))
