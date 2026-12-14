import torchaudio

if not hasattr(torchaudio, 'list_audio_backends'):
    torchaudio.list_audio_backends = lambda: []

import torch
import numpy as np
import pyaudio
from speechbrain.inference.speaker import EncoderClassifier


def create_fingerprint():
    classifier = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb")

    # Audio settings
    RATE = 16000
    CHUNK = 1024
    RECORD_SECONDS = 5

    p = pyaudio.PyAudio()
    stream = p.open(format=pyaudio.paInt16, channels=1, rate=RATE, input=True, frames_per_buffer=CHUNK)

    print(f"--- Recording fingerprint for {RECORD_SECONDS} seconds. SPEAK NOW! ---")
    frames = []
    for _ in range(0, int(RATE / CHUNK * RECORD_SECONDS)):
        data = stream.read(CHUNK)
        frames.append(np.frombuffer(data, dtype=np.int16))

    print("--- Recording Complete. Processing... ---")
    audio_data = np.concatenate(frames).astype(np.float32) / 32768.0

    # Extract embedding
    with torch.no_grad():
        embedding = classifier.encode_batch(torch.tensor(audio_data).unsqueeze(0))
        # Ensure it's the right shape for the main script
        fingerprint = embedding.squeeze().cpu().numpy()

    np.save("../task6/fingerprint.npy", fingerprint)
    print(f"New fingerprint saved! Shape: {fingerprint.shape} (Should be 192)")

    stream.stop_stream()
    stream.close()
    p.terminate()


if __name__ == "__main__":
    create_fingerprint()