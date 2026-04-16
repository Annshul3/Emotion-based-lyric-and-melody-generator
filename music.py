import os

def generate_music(prompt):
    try:
        from audiocraft.models import MusicGen
        import soundfile as sf

        print("Using MusicGen...")

        model = MusicGen.get_pretrained("facebook/musicgen-small")
        model.set_generation_params(duration=10)

        wav = model.generate([prompt])
        audio = wav[0].cpu().numpy()

        os.makedirs("output", exist_ok=True)
        sf.write("output/music.wav", audio.T, 32000)

    except Exception as e:
        print("MusicGen failed, using fallback:", e)

        # 🔥 fallback: generate simple tone
        import numpy as np
        import soundfile as sf

        sr = 32000
        t = np.linspace(0, 5, sr * 5)
        audio = 0.2 * np.sin(2 * np.pi * 220 * t)

        os.makedirs("output", exist_ok=True)
        sf.write("output/music.wav", audio, sr)