import os
import numpy as np
import whisper
from pydub import AudioSegment
from tempfile import mktemp
import joblib
import glob
import librosa
import torch
import warnings

# --- SPEECHBRAIN IMPORTS ---
from speechbrain.inference.speaker import EncoderClassifier

# Suppress warnings
warnings.filterwarnings('ignore', category=UserWarning)

# --- GLOBAL MODEL INITIALIZATION (Same as train_nn_model.py) ---
# Initialize the speaker encoder once when the application starts
try:
    # Use CPU/CUDA check
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Use the stable model, as required
    speaker_encoder = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb", 
        run_opts={"device": device}
    )
    print(f"SpeechBrain Encoder Loaded successfully on {device}.")
except Exception as e:
    print(f"FATAL ERROR: Could not load SpeechBrain model for diarization. Error: {e}")
    speaker_encoder = None

# Load Whisper model once
whisper_model = whisper.load_model("base")

# Folder to store speaker embeddings (retained for project structure)
EMBEDDINGS_FOLDER = "embeddings"
os.makedirs(EMBEDDINGS_FOLDER, exist_ok=True)

# Path to the trained speaker model
MODEL_PATH = "speaker_nn_model.pkl"

# Note: The original train_speaker function is obsolete
def train_speaker(name, path):
    """Placeholder function - training is handled by train_nn_model.py."""
    print("Warning: train_speaker is obsolete. Use train_nn_model.py to generate the speaker model.")


def get_speaker_embedding(audio_path):
    """
    Generates a 512-dimension ECAPA-TDNN embedding vector from an audio file 
    using the SpeechBrain model.
    """
    if speaker_encoder is None:
        return None

    try:
        # Load audio at the required 16kHz sample rate
        wav, sr = librosa.load(audio_path, sr=16000)
        
        # Check for minimum duration (e.g., 0.5 seconds)
        if wav.shape[0] < 16000 * 0.5: 
            return None 

        wav_tensor = torch.from_numpy(wav).float().unsqueeze(0)
        
        with torch.no_grad():
            # Get embedding from SpeechBrain encoder
            embedding = speaker_encoder.encode_batch(wav_tensor)
            
        embedding = embedding.squeeze().cpu().numpy()
        
        # Normalize the embedding vector
        embedding = embedding / np.linalg.norm(embedding)
        return embedding
        
    except Exception as e:
        # Simplified error handling for the application
        return None


def diarize_conversation(path):
    """Transcribe and assign speaker labels to segments using a trained model."""
    # Check if the model exists (needs to be trained first)
    if not os.path.exists(MODEL_PATH):
        return [{"speaker": "Error", "text": "Model not found. Please train a model first by running 'train_nn_model.py'."}]

    # Check if the encoder loaded successfully
    if speaker_encoder is None:
        return [{"speaker": "Error", "text": "SpeechBrain Encoder failed to load. Cannot diarize."}]

    # Load the trained MLP model
    print("Loading trained neural network model...")
    model = joblib.load(MODEL_PATH)
    
    # 🚨 CRITICAL FIX: Add a safety check for the corrupt model 🚨
    # This prevents the "AttributeError: 'MLPClassifier' object has no attribute 'classes_'"
    if not hasattr(model, 'classes_'):
        return [{"speaker": "Error", "text": "Trained model is corrupted or incomplete. Please run 'python train_nn_model.py' again and ensure it finishes successfully."}]

    known_speakers = model.classes_
    print(f"Model loaded. Recognized speakers: {list(known_speakers)}")

    # Convert audio to a standard WAV format for Whisper and segment processing
    audio = AudioSegment.from_file(path)
    wav_path = mktemp(suffix=".wav")
    audio.export(wav_path, format="wav")
    print("Audio converted to WAV for processing.")

    # Transcribe with Whisper
    result = whisper_model.transcribe(wav_path, language="en", fp16=False)
    segments = result["segments"]
    print(f"Whisper transcribed audio into {len(segments)} segments.")
    
    labeled_segments = []
    CONFIDENCE_THRESHOLD = 0.5 # Threshold for speaker prediction confidence
    
    for seg in segments:
        start = seg["start"]
        end = seg["end"]
        text = seg["text"]

        # Skip short/empty segments
        if not text or len(text.strip()) == 0 or (end - start) < 0.5: 
            labeled_segments.append({"speaker": "Unknown", "text": text.strip()})
            continue

        # --- Extract Segment Audio and Embedding ---
        temp_segment_path = mktemp(suffix=".wav")
        # Extract audio segment and save it temporarily
        audio[start * 1000 : end * 1000].export(temp_segment_path, format="wav")
        
        # Generate the SpeechBrain embedding
        embed = get_speaker_embedding(temp_segment_path)
        os.remove(temp_segment_path) # Clean up temporary file

        if embed is None:
            labeled_segments.append({"speaker": "Unknown", "text": text.strip()})
            continue

        # Reshape the embedding for the MLP model's prediction
        embedding_for_prediction = embed.reshape(1, -1)
        
        # Get probabilities and prediction
        probabilities = model.predict_proba(embedding_for_prediction)[0]
        
        # Get the index of the highest probability
        prediction_index = np.argmax(probabilities)
        
        # NOTE: We use the 'known_speakers' variable from the model package loaded earlier
        predicted_speaker = known_speakers[prediction_index] 
        confidence = probabilities[prediction_index]

        # 🚨 DEBUG OUTPUT 🚨
        # Print the segment's details to the terminal for debugging
        print(f"Segment: {start:.1f}-{end:.1f}s | Predicted: {predicted_speaker} | Confidence: {confidence:.3f} | Text: {text.strip()[:40]}...")
        # -------------------

        # Apply the confidence threshold
        if confidence >= CONFIDENCE_THRESHOLD:
            labeled_segments.append({"speaker": predicted_speaker, "text": text.strip()})
        else:
            labeled_segments.append({"speaker": "Unknown", "text": text.strip()})


        

    os.remove(wav_path) # Clean up the full WAV conversion file
    return labeled_segments