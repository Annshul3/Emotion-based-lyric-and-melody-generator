from transformers import pipeline

# Load once (global)
sentiment_model = pipeline(
    "sentiment-analysis",
    model="distilbert/distilbert-base-uncased-finetuned-sst-2-english"
)


def extract_mood(user_input):
    result = sentiment_model(user_input)[0]
    label = result["label"]

    text = user_input.lower()

    
    if label == "NEGATIVE":
        if any(w in text for w in ["angr", "rag", "mad", "hat"]):
            return "angry"
        if any(w in text for w in ["dark", "death", "fear", "alon"]):
            return "dark"
        return "sad"

    
    if label == "POSITIVE":
        if any(w in text for w in ["love", "heart", "kiss"]):
            return "romantic"
        if any(w in text for w in ["excit", "ener", "run", "party"]):
            return "energetic"
        return "happy"

    return "calm"