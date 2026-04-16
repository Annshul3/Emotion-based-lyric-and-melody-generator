from transformers import pipeline
from rag import retrieve
import re

generator = pipeline("text2text-generation", model="google/flan-t5-large")


# ── Split flat retrieved lyric string into verses ────────────
def split_lyric_string(text):
    text = text.strip().strip('"')

    # Parenthetical lines get their own line
    text = re.sub(r'\s*\(', '\n(', text)
    text = re.sub(r'\)\s*', ')\n', text)

    # Split before capitalized words that follow lowercase
    text = re.sub(r'([a-z,])\s+([A-Z])', r'\1\n\2', text)

    # Clean and collect non-empty lines
    lines = [l.strip() for l in text.split('\n') if l.strip()]

    # Group into 4-line verses
    verses = []
    for i in range(0, len(lines), 4):
        verses.append('\n'.join(lines[i:i + 4]))

    return '\n\n'.join(verses)


# ── Process RAG context ──────────────────────────────────────
def process_context(context):
    if isinstance(context, list):
        cleaned = []
        for item in context[:4]:
            if isinstance(item, dict):
                text = item.get("text", "")
            else:
                text = str(item)
            cleaned.append(split_lyric_string(text))
        return "\n\n".join(cleaned)
    return split_lyric_string(str(context))


# ── Clean model output ───────────────────────────────────────
def clean_lyrics(text):
    text = re.sub(r'"', '', text)
    text = re.sub(r"'", "", text)
    text = re.sub(r'[^a-zA-Z0-9\s\n]', '', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r' +', ' ', text)
    return text.strip()


# ── Force verse structure on any output format ───────────────
def sentence_to_verses(text, words_per_line=6, lines_per_verse=4):
    # Cut prompt bleed if model repeated part of the prompt
    if "Song:" in text:
        text = text.split("Song:")[-1]

    # Remove punctuation that breaks splitting
    text = re.sub(r'[^\w\s]', '', text)
    text = text.strip()

    # Chunk words into lines
    words = text.split()
    lines = []
    for i in range(0, len(words), words_per_line):
        line = " ".join(words[i:i + words_per_line])
        if line:
            lines.append(line)

    # Group lines into verses
    verses = []
    for i in range(0, len(lines), lines_per_verse):
        verse_lines = lines[i:i + lines_per_verse]
        if verse_lines:
            verses.append("\n".join(verse_lines))

    return "\n\n".join(verses)


# ── Validate output ──────────────────────────────────────────
def is_bad_output(text):
    bad_words = ["write", "song", "you", "need", "there is"]
    lines = [l for l in text.split("\n") if l.strip()]
    return len(lines) < 4 or any(b in text.lower() for b in bad_words)


# ── Main generator ───────────────────────────────────────────
def generate_lyrics(user_input, mood):

    # RAG retrieval + context formatting
    context = retrieve(user_input)
    context = process_context(context)

    prompt = f"""Complete the song in verse format. Each verse has 4 lines. Blank line between verses.

Example:
Walking through the rain alone
Every step feels like a stone
Nothing left but shadows here
Fading fast with every tear

Another day another night
Searching for a fading light
Words I said I cant take back
Stuck upon this broken track

Now write a {mood} song about {user_input} in the same verse format.
Use this style as inspiration:
{context}

Song:
"""

    for attempt in range(3):
        output = generator(
            prompt,
            max_length=300,
            do_sample=True,
            temperature=0.85,
            repetition_penalty=1.3,
        )[0]["generated_text"]

        # Clean then force verse structure regardless of model output
        lyrics = clean_lyrics(output)
        lyrics = sentence_to_verses(lyrics)

        if not is_bad_output(lyrics):
            return lyrics

        print(f"Attempt {attempt + 1}: regenerating...")

    # Fallback — return whatever we have formatted as verses
    return lyrics