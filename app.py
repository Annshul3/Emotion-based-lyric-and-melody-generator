from flask import Flask, render_template, request
from generate import generate_lyrics
from syllable_tune import generate_tune_from_lyrics, detect_mood
from scoring import score_lyrics_and_melody, print_report
import threading
from mood_model import extract_mood

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    lyrics     = ""
    audio_file = None
    error      = None
    report     = None

    if request.method == "POST":
        user_input = request.form["mood"].strip()
        mood = extract_mood(user_input)
        results = {}
        def gen_lyrics():
            print("=== GENERATE LYRICS CALLED ===")
            results["lyrics"] = generate_lyrics(user_input,mood)

        def gen_music():
            print("=== DEBUG LYRICS ===")
            print(results.get("lyrics"))
            lyrics = results.get("lyrics", "")
            results["audio"] = generate_tune_from_lyrics(lyrics)

        gen_lyrics()
        gen_music()

        lyrics     = results.get("lyrics", "")
        audio_file = results.get("audio", None)
        print(lyrics)
        if not audio_file:
            error = "Music generation failed. Check console."

        # ── Score lyrics and melody ──
        if lyrics:
            detected = detect_mood(lyrics)
            report   = score_lyrics_and_melody(mood, lyrics, detected)
            print_report(report)

    return render_template(
        "index.html",
        lyrics=lyrics,
        audio=audio_file,
        error=error,
        report=report
    )

if __name__ == "__main__":
    app.run(debug=True)