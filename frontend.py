import torchaudio
import sys

if not hasattr(torchaudio, "list_audio_backends"):
    torchaudio.list_audio_backends = lambda: []

import streamlit as st
import pyaudio
import numpy as np
import torch
import collections
import threading
import ollama
from faster_whisper import WhisperModel
from speechbrain.inference.speaker import EncoderClassifier

# --- 1. CONFIGURATION & MODELS ---
SAMPLE_RATE = 16000
WINDOW_DURATION = 10
THRESHOLD = 0.35


@st.cache_resource
def load_models():
    """Initializes and caches AI models to prevent reloading."""
    stt_model = WhisperModel("small", device="cpu", compute_type="int8")
    speaker_model = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        run_opts={"device": "cpu"}
    )
    # Load Fingerprint
    try:
        target_fingerprint = torch.from_numpy(np.load("../task6/fingerprint.npy")).float()
    except FileNotFoundError:
        st.error("Missing 'fingerprint.npy'. Please ensure the fingerprint file is in the correct directory.")
        target_fingerprint = None
    return stt_model, speaker_model, target_fingerprint


# --- 2. MODULAR LOGIC FUNCTIONS ---

def is_target_speaker(audio_data, speaker_model, target_fingerprint):
    """Modular function to verify the doctor's biometric identity."""
    try:
        segment_tensor = torch.tensor(audio_data).unsqueeze(0)
        with torch.no_grad():
            current_embedding = speaker_model.encode_batch(segment_tensor)

        target = target_fingerprint.flatten()
        current = current_embedding.flatten()
        sim = torch.nn.functional.cosine_similarity(target[None, :], current[None, :])
        return sim.item() > THRESHOLD
    except:
        return False


def generate_prescription(transcript):
    """Modular function to synthesize the final prescription via Ollama."""
    clean_text = " ".join(list(dict.fromkeys(transcript)))
    if not clean_text.strip():
        return "No authorized speech detected during the session."

    prompt = (f"Extract a medical prescription from this transcript. Format it professionally. "
              f"Only include medications and dosages. Transcript: {clean_text}")

    response = ollama.generate(model="llama3", prompt=prompt)
    return response['response']


# --- 3. STREAMLIT UI SETUP ---

st.set_page_config(page_title="Medical Scribe", page_icon="⚕️", layout="centered")

# Custom CSS for "Invisible" UI aesthetic
st.markdown("""
    <style>
    .main { background-color: #ffffff; }
    .stStatus { font-size: 24px; font-weight: bold; }
    .status-listening { color: #9e9e9e; font-style: italic; }
    .status-identified { color: #2e7d32; }
    </style>
    """, unsafe_allow_html=True)

st.title("⚕️ AI Medical Scribe")
st.caption("Distraction-free biometric clinical documentation")

# Initialize Session State
if 'recording' not in st.session_state:
    st.session_state.recording = False
if 'transcript' not in st.session_state:
    st.session_state.transcript = []

# Load Models once
stt_model, speaker_model, target_fingerprint = load_models()

# --- 4. MAIN CONTROL FLOW ---

# Status Area (High-speed feedback)
status_placeholder = st.empty()
transcript_placeholder = st.empty()

if not st.session_state.recording:
    if st.button("▶️ Start Consultation", use_container_width=True):
        st.session_state.recording = True
        st.session_state.transcript = []
        st.rerun()

else:
    if st.button("🛑 Stop & Generate Prescription", use_container_width=True):
        st.session_state.recording = False
        with st.spinner("Synthesizing clinical output..."):
            final_output = generate_prescription(st.session_state.transcript)
            st.session_state.final_result = final_output
        st.rerun()

    # Active Recording Loop
    status_placeholder.markdown('<p class="status-listening">● Listening...</p>', unsafe_allow_html=True)

    # Audio Buffer Setup
    audio = pyaudio.PyAudio()
    stream = audio.open(format=pyaudio.paInt16, channels=1, rate=SAMPLE_RATE, input=True, frames_per_buffer=1024)
    buffer = collections.deque(maxlen=SAMPLE_RATE * 5)  # 5 second chunks for processing

    try:
        # This loop simulates the CLI "start()" behavior within the UI
        while st.session_state.recording:
            data = stream.read(4096, exception_on_overflow=False)
            audio_np = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
            buffer.extend(audio_np)

            if len(buffer) >= SAMPLE_RATE * 2:  # Process every 2 seconds
                current_audio = np.array(list(buffer))

                if is_target_speaker(current_audio, speaker_model, target_fingerprint):
                    status_placeholder.markdown('<p class="status-identified">● Identified Voice: Active</p>',
                                                unsafe_allow_html=True)

                    segments, _ = stt_model.transcribe(current_audio, language="en", vad_filter=True)
                    for segment in segments:
                        text = segment.text.strip()
                        if text not in st.session_state.transcript:
                            st.session_state.transcript.append(text)
                            transcript_placeholder.write(f"**Live Transcript:** {text}")
                else:
                    status_placeholder.markdown(
                        '<p class="status-listening">● Listening (Ignoring background noise)...</p>',
                        unsafe_allow_html=True)

            # Brief sleep to prevent UI freeze
            import time

            time.sleep(0.1)

    except Exception as e:
        st.error(f"Stream Error: {e}")
    finally:
        # Check if the stream exists and is actually running before stopping
        if 'stream' in locals():
            try:
                if stream.is_active():
                    stream.stop_stream()
                stream.close()
            except Exception:
                pass  # Already closed or interrupted

        if 'audio' in locals():
            audio.terminate()

# --- 5. FINAL OUTPUT DISPLAY ---
if 'final_result' in st.session_state and not st.session_state.recording:
    st.divider()
    st.subheader("Final Structured Prescription")
    st.text_area("Llama 3 Output", value=st.session_state.final_result, height=300)
    if st.button("Clear Session"):
        del st.session_state.final_result
        st.rerun()