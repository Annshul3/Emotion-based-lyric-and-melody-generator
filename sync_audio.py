from pydub import AudioSegment

def merge_audio(n):
    music = AudioSegment.from_wav("output/music.wav")
    final = music

    for i in range(n):
        try:
            voice = AudioSegment.from_wav(f"output/line_{i}.wav")
            final = final.overlay(voice, position=i * 2000)
        except:
            continue

    final.export("output/final_song.wav", format="wav")