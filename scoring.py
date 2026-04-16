import re
import numpy as np

# ── VADER Sentiment (no model download needed) ────────────────────────────────
try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    vader = SentimentIntensityAnalyzer()
    VADER_AVAILABLE = True
except ImportError:
    VADER_AVAILABLE = False
    print("[Scoring] VADER not installed. Run: pip install vaderSentiment")

# ── Emotion keyword lexicon ───────────────────────────────────────────────────
EMOTION_LEXICON = {
    "happy": {
        "positive": ["happy","joy","smile","laugh","bright","sun","cheer","fun",
                     "glad","light","dance","free","wonderful","beautiful","celebrate",
                     "delight","warm","bliss","glow","sing"],
        "negative": ["sad","cry","pain","dark","alone","hate","fear","cold","empty","lost"]
    },
    "sad": {
        "positive": ["sad","cry","tear","pain","hurt","lost","alone","grief","sorrow",
                     "miss","broken","empty","hollow","dark","silence","weep","mourn",
                     "fade","gone","ache"],
        "negative": ["happy","joy","laugh","cheer","bright","celebrate","dance","fun","smile","glow"]
    },
    "angry": {
        "positive": ["angry","rage","hate","fire","burn","fight","fury","mad","scream",
                     "destroy","break","shatter","war","rebel","blaze","storm","clash",
                     "force","strike","wrath"],
        "negative": ["peace","calm","gentle","soft","love","tender","quiet","still","dream","breathe"]
    },
    "romantic": {
        "positive": ["love","heart","kiss","tender","rose","forever","darling","sweet",
                     "hold","embrace","dream","together","soul","desire","passion","adore",
                     "cherish","eternity","beauty","grace"],
        "negative": ["hate","rage","fight","burn","destroy","dark","cold","empty","alone","fear"]
    },
    "energetic": {
        "positive": ["run","dance","move","power","strong","alive","wild","rise","energy",
                     "go","push","break","fly","rush","surge","ignite","explode","unstoppable",
                     "charge","drive"],
        "negative": ["still","quiet","slow","calm","rest","sleep","fade","weak","tired","stop"]
    },
    "dark": {
        "positive": ["dark","shadow","death","fear","cold","empty","hollow","void","silence",
                     "bleed","consume","despair","abyss","decay","shatter","forgotten",
                     "ghost","numb","dread","collapse"],
        "negative": ["happy","bright","love","joy","warm","smile","hope","light","cheer","safe"]
    },
    "calm": {
        "positive": ["calm","peace","still","gentle","soft","quiet","dream","float","breathe",
                     "serene","rest","slow","ease","tranquil","pure","clear","flow","drift",
                     "settle","release"],
        "negative": ["rush","loud","fight","run","angry","rage","scream","panic","stress","burn"]
    },
}

# Vader compound ranges for each mood
VADER_MOOD_RANGES = {
    "happy":     (0.3,  1.0),
    "sad":       (-1.0, -0.1),
    "angry":     (-1.0, -0.2),
    "romantic":  (0.2,  1.0),
    "energetic": (0.1,  1.0),
    "dark":      (-1.0, -0.1),
    "calm":      (-0.1, 0.4),
}


# ── 1. Sentiment Accuracy Score ───────────────────────────────────────────────

def sentiment_accuracy_score(mood, lyrics):
    """
    Compare input mood vs generated lyrics sentiment using VADER.
    Returns score 0-100.
    """
    if not VADER_AVAILABLE:
        return None, "VADER not installed"

    scores    = vader.polarity_scores(lyrics)
    compound  = scores["compound"]
    expected  = VADER_MOOD_RANGES.get(mood, (-1.0, 1.0))
    low, high = expected

    # Check if compound falls in expected range
    if low <= compound <= high:
        # How centered is it in the expected range?
        range_size  = high - low
        center      = (low + high) / 2
        distance    = abs(compound - center)
        accuracy    = 100 - (distance / (range_size / 2)) * 30
    else:
        # How far outside the range?
        if compound < low:
            distance = low - compound
        else:
            distance = compound - high
        accuracy = max(0, 60 - distance * 100)

    detail = {
        "compound":        round(compound, 3),
        "positive":        round(scores["pos"], 3),
        "negative":        round(scores["neg"], 3),
        "neutral":         round(scores["neu"], 3),
        "expected_range":  expected,
        "in_range":        low <= compound <= high,
    }

    return round(accuracy, 1), detail


# ── 2. Emotion Consistency Score ──────────────────────────────────────────────

def emotion_consistency_score(mood, lyrics):
    """
    % of lines matching intended emotion based on keyword lexicon.
    Returns score 0-100 and per-line breakdown.
    """
    lexicon      = EMOTION_LEXICON.get(mood, {})
    positive_kws = lexicon.get("positive", [])
    negative_kws = lexicon.get("negative", [])

    lines = [l.strip() for l in lyrics.split("\n") if l.strip()]
    if not lines:
        return 0, []

    line_results = []
    matching     = 0

    for line in lines:
        line_lower   = line.lower()
        pos_hits     = [kw for kw in positive_kws if kw in line_lower]
        neg_hits     = [kw for kw in negative_kws if kw in line_lower]

        if pos_hits and not neg_hits:
            status = "match"
            matching += 1
        elif pos_hits and neg_hits:
            status = "mixed"
            matching += 0.5
        elif neg_hits:
            status = "mismatch"
        else:
            status = "neutral"
            matching += 0.5  # neutral lines don't hurt

        line_results.append({
            "line":       line,
            "status":     status,
            "mood_words": pos_hits,
            "anti_words": neg_hits,
        })

    score = round((matching / len(lines)) * 100, 1)
    return score, line_results


# ── 3. Lexical Diversity Score ────────────────────────────────────────────────

def lexical_diversity_score(lyrics):
    """
    Type-Token Ratio: unique words / total words.
    Higher = more varied vocabulary.
    Returns score 0-100.
    """
    words       = re.findall(r'\b\w+\b', lyrics.lower())
    if not words:
        return 0, {}

    total       = len(words)
    unique      = len(set(words))
    ttr         = unique / total
    score       = round(ttr * 100, 1)

    detail = {
        "total_words":  total,
        "unique_words": unique,
        "ttr":          round(ttr, 3),
        "repeated":     [w for w in set(words) if words.count(w) > 2]
    }
    return score, detail


# ── 4. Structure Score ────────────────────────────────────────────────────────

def structure_score(lyrics):
    """
    Checks if lyrics have proper verse structure.
    Returns score 0-100.
    """
    lines        = [l.strip() for l in lyrics.split("\n") if l.strip()]
    total_lines  = len(lines)
    score        = 0
    detail       = {}

    # At least 8 lines
    if total_lines >= 8:
        score += 30
    elif total_lines >= 4:
        score += 15

    # Lines are reasonable length (4-15 words)
    good_length = sum(1 for l in lines if 4 <= len(l.split()) <= 15)
    length_pct  = good_length / total_lines if total_lines else 0
    score      += round(length_pct * 40)

    # No repeated lines (repetition penalty)
    unique_lines = len(set(l.lower() for l in lines))
    repeat_ratio = unique_lines / total_lines if total_lines else 1
    score       += round(repeat_ratio * 30)

    detail = {
        "total_lines":   total_lines,
        "good_length_%": round(length_pct * 100, 1),
        "unique_lines":  unique_lines,
        "repeat_ratio":  round(repeat_ratio, 2),
    }

    return min(score, 100), detail


# ── 5. Melody-Mood Alignment Score ───────────────────────────────────────────

def melody_mood_alignment_score(mood, detected_mood):
    """
    Checks if the mood detected from lyrics matches
    what was used to generate the melody.
    Returns score 0-100.
    """
    if mood == detected_mood:
        score  = 100
        status = "Perfect match"
    else:
        # Partial credit for similar moods
        similar_moods = {
            "happy":     ["energetic", "romantic"],
            "sad":       ["dark", "calm"],
            "angry":     ["dark", "energetic"],
            "romantic":  ["happy", "calm"],
            "energetic": ["happy", "angry"],
            "dark":      ["sad", "angry"],
            "calm":      ["sad", "romantic"],
        }
        if detected_mood in similar_moods.get(mood, []):
            score  = 55
            status = f"Close mismatch (similar mood: {detected_mood})"
        else:
            score  = 10
            status = f"Mismatch (detected: {detected_mood}, expected: {mood})"

    return score, status


# ── 6. Overall Score ──────────────────────────────────────────────────────────

def compute_overall_score(sentiment, consistency, diversity, structure, alignment):
    """Weighted average of all scores."""
    weights = {
        "sentiment":   0.30,
        "consistency": 0.30,
        "diversity":   0.15,
        "structure":   0.15,
        "alignment":   0.10,
    }

    scores = {
        "sentiment":   sentiment   or 0,
        "consistency": consistency or 0,
        "diversity":   diversity   or 0,
        "structure":   structure   or 0,
        "alignment":   alignment   or 0,
    }

    overall = sum(scores[k] * weights[k] for k in weights)
    return round(overall, 1)


def grade(score):
    if score >= 85: return "A"
    if score >= 70: return "B"
    if score >= 55: return "C"
    if score >= 40: return "D"
    return "F"


# ── Master function ───────────────────────────────────────────────────────────

def score_lyrics_and_melody(mood, lyrics, detected_mood=None):
    """
    Run all scoring systems and return full report.

    Args:
        mood:           The mood the user typed in (e.g. "happy")
        lyrics:         The generated lyrics string
        detected_mood:  The mood detected from lyrics (from syllable_tune.detect_mood)
                        If None, will detect internally

    Returns:
        dict with all scores and details
    """
    if detected_mood is None:
        # Simple internal detection if not provided
        from syllable_tune import detect_mood
        detected_mood = detect_mood(lyrics)

    # Run all scorers
    sent_score,  sent_detail  = sentiment_accuracy_score(mood, lyrics)
    cons_score,  cons_detail  = emotion_consistency_score(mood, lyrics)
    div_score,   div_detail   = lexical_diversity_score(lyrics)
    struct_score,struct_detail= structure_score(lyrics)
    align_score, align_status = melody_mood_alignment_score(mood, detected_mood)

    overall = compute_overall_score(
        sent_score, cons_score, div_score, struct_score, align_score
    )

    report = {
        "overall_score": overall,
        "grade":         grade(overall),
        "input_mood":    mood,
        "detected_mood": detected_mood,
        "scores": {
            "sentiment_accuracy": {
                "score":       sent_score,
                "description": "How well lyrics sentiment matches intended mood",
                "detail":      sent_detail,
            },
            "emotion_consistency": {
                "score":       cons_score,
                "description": "% of lines matching intended emotion",
                "detail":      cons_detail,
            },
            "lexical_diversity": {
                "score":       div_score,
                "description": "Vocabulary variety (avoids repetition)",
                "detail":      div_detail,
            },
            "structure": {
                "score":       struct_score,
                "description": "Verse structure quality",
                "detail":      struct_detail,
            },
            "melody_alignment": {
                "score":       align_score,
                "description": "Melody mood matches lyrics mood",
                "detail":      align_status,
            },
        }
    }

    return report


def print_report(report):
    """Pretty print the scoring report to console."""
    print("\n" + "="*55)
    print(f"  LYRICGEN SCORING REPORT")
    print("="*55)
    print(f"  Input Mood    : {report['input_mood'].upper()}")
    print(f"  Detected Mood : {report['detected_mood'].upper()}")
    print(f"  Overall Score : {report['overall_score']}/100  [{report['grade']}]")
    print("="*55)

    for key, data in report["scores"].items():
        score = data["score"]
        label = key.replace("_", " ").title()
        bar   = " " * int((score or 0) // 5) + " " * (20 - int((score or 0) // 5))
        print(f"\n  {label}")
        print(f"  {bar} {score}/100")
        print(f"   {data['description']}")

        # Extra detail for consistency (line by line)
        if key == "emotion_consistency" and isinstance(data["detail"], list):
            print()
            for item in data["detail"]:
                print(f"    {item['status']}  \"{item['line'][:50]}\"")
                if item["mood_words"]:
                    print(f"           mood words: {item['mood_words']}")

    print("\n" + "="*55 + "\n")