import json

def clean_data(input_path, output_path, limit=5000):
    cleaned = []

    with open(input_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= limit:
                break

            try:
                item = json.loads(line)

                cleaned.append({
                    "artist": item.get("Artist(s)", ""),
                    "song": item.get("song", ""),
                    "lyrics": item.get("text", ""),
                    "emotion": item.get("emotion", "").lower(),
                    "genre": item.get("Genre", "")
                })

            except Exception as e:
                continue

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(cleaned, f, indent=2)

    print(f"Processed {len(cleaned)} songs")

if __name__ == "__main__":
    clean_data(
        "data/raw/songs.json",
        "data/processed/songs_cleaned.json",
        limit=5000   #  change this if needed
    )