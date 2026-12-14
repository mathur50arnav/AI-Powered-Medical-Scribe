import torchaudio
import sys

if not hasattr(torchaudio, 'list_audio_backends'):
    torchaudio.list_audio_backends = lambda: []

import pyaudio
import numpy as np
import ollama
import threading
import collections
import torch
from faster_whisper import WhisperModel
from speechbrain.inference.speaker import EncoderClassifier

# Constants
MODEL_SIZE = "small"
OLLAMA_MODEL = "llama3"
SAMPLE_RATE = 16000
WINDOW_DURATION = 10
THRESHOLD = 0.35  # Adjust this: higher = more strict, lower = more loose


class MedicalScribe:
    def __init__(self):
        print("--- Initializing Scribe Models ---")
        # Load STT Model
        self.stt_model = WhisperModel(MODEL_SIZE, device="cpu", compute_type="int8")

        # Load Speaker ID Model
        self.speaker_model = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            run_opts={"device": "cpu"}
        )

        # Load Fingerprint
        try:
            self.target_fingerprint = torch.from_numpy(np.load("../task6/fingerprint.npy")).float()
            print(f"Loaded fingerprint (Size: {self.target_fingerprint.numel()})")
        except FileNotFoundError:
            print("Error: 'fingerprint.npy' not found. Please generate it first.")
            sys.exit(1)

        self.audio_buffer = collections.deque(maxlen=WINDOW_DURATION * SAMPLE_RATE)
        self.full_transcript = []
        self.is_running = True

    def is_target_speaker(self, audio_data):
        try:
            segment_tensor = torch.tensor(audio_data).unsqueeze(0)
            with torch.no_grad():
                current_embedding = self.speaker_model.encode_batch(segment_tensor)

            # Flatten to 1D for comparison
            target = self.target_fingerprint.flatten()
            current = current_embedding.flatten()

            # Compute Cosine Similarity
            sim = torch.nn.functional.cosine_similarity(target[None, :], current[None, :])
            return sim.item() > THRESHOLD
        except Exception:
            return False

    def get_prescription(self):

        print("\n\n--- 🩺 Processing Medical Transcript ---")

        # Filter duplicates and join
        clean_text = " ".join(list(dict.fromkeys(self.full_transcript)))

        if not clean_text.strip():
            print("No valid conversation was recorded from the identified speaker.")
            return

        prompt = (f"Extract a medical prescription from this transcript. Format it professionally. "
                  f"Only include medications and dosages. Transcript: {clean_text}")

        try:
            response = ollama.generate(model=OLLAMA_MODEL, prompt=prompt)
            print("\n--- FINAL PRESCRIPTION OUTPUT ---")
            print(response['response'])
        except Exception as e:
            print(f"Ollama Error: {e}")

    def transcribe_loop(self):

        last_text = ""
        while self.is_running:
            # Wait for at least 2 seconds of audio
            if len(self.audio_buffer) < SAMPLE_RATE * 2:
                continue

            audio_data = np.array(list(self.audio_buffer), dtype=np.float32)

            # Only transcribe if the speaker matches our fingerprint
            if self.is_target_speaker(audio_data):
                segments, _ = self.stt_model.transcribe(audio_data, language="en", vad_filter=True)
                current_text = " ".join([s.text for s in segments]).strip()

                if current_text and current_text != last_text:
                    print(f"\rIdentified Voice: {current_text}", end="", flush=True)
                    last_text = current_text
                    if current_text not in self.full_transcript:
                        self.full_transcript.append(current_text)

    def start(self):
        audio = pyaudio.PyAudio()
        stream = audio.open(format=pyaudio.paInt16, channels=1, rate=SAMPLE_RATE, input=True)

        # Start transcription thread
        threading.Thread(target=self.transcribe_loop, daemon=True).start()

        print("\nScribe Active. Recording only the identified speaker...")
        print("Press Ctrl+C to stop and generate the prescription.\n")

        try:
            while True:
                data = stream.read(1024, exception_on_overflow=False)
                self.audio_buffer.extend(np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0)
        except KeyboardInterrupt:
            print("\nStopping Scribe...")
            self.is_running = False
            stream.stop_stream()
            stream.close()
            # This is where the AttributeError was occurring; fixed by correct alignment
            self.get_prescription()


if __name__ == "__main__":
    MedicalScribe().start()