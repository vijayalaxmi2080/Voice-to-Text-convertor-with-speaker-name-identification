import os
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
import glob
import librosa
import warnings

# --- NEW IMPORTS FOR VOICE EMBEDDING ---
import torch
from speechbrain.inference.speaker import EncoderClassifier
# ---------------------------------------

# Suppress warnings
warnings.filterwarnings('ignore', category=UserWarning)

# --- GLOBAL MODEL INITIALIZATION ---
try:
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    speaker_encoder = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb", 
        run_opts={"device": device}
    )
 
except Exception as e:
    print(f"ERROR: Could not load SpeechBrain model. Check your torch/speechbrain installation. Error: {e}")
    speaker_encoder = None
# -----------------------------------

# Folder where raw audio training samples are stored
TRAINING_AUDIO_FOLDER = "uploads"
MODEL_PATH = "speaker_nn_model.pkl"

def get_speaker_embedding(audio_path):
    """
    Generates a 512-dimension ECAPA-TDNN embedding vector from an audio file.
    (Identical to the function in diarize.py)
    """
    if speaker_encoder is None:
        return None

    try:
        wav, sr = librosa.load(audio_path, sr=16000)
        
        if wav.shape[0] < 16000 * 0.5: 
             return None 

        wav_tensor = torch.from_numpy(wav).float().unsqueeze(0)
        
        # --- REPLACED PLACEHOLDER WITH SPEECHBRAIN LOGIC ---
        with torch.no_grad():
            embedding = speaker_encoder.encode_batch(wav_tensor)
            
        embedding = embedding.squeeze().cpu().numpy()
        # --- END OF REPLACEMENT ---

        embedding = embedding / np.linalg.norm(embedding)
        return embedding
        
    except Exception as e:
        # Check if the file is valid audio
        if "No audio file" in str(e):
             print(f"Skipping non-audio file: {audio_path}")
        else:
             print(f"Error generating embedding for {audio_path}: {e}")
        return None


def train_speaker_model():
    """
    Generates embeddings from raw audio samples using the new model, 
    then trains an MLPClassifier and saves the model.
    """
    if speaker_encoder is None:
         print("FATAL: Cannot train model because SpeechBrain encoder failed to load.")
         return
         
    print("Starting new workflow: Generating robust ECAPA-TDNN embeddings and training NN model...")

    embeddings = []
    labels = []
    
    # Load raw audio files (assuming .wav is the standard format, check other formats if needed)
    for fname in glob.glob(os.path.join(TRAINING_AUDIO_FOLDER, "*.wav")):
        
        # Extract base name for consistent labeling (e.g., 'shwetha_1' -> 'shwetha')
        base_name = os.path.basename(fname).replace(".wav", "")
        speaker_name = base_name.split('_')[0] 
        
        embedding = get_speaker_embedding(fname)
        
        if embedding is None:
            continue
            
        embeddings.append(embedding)
        labels.append(speaker_name)
    
    if len(set(labels)) < 2:
        print("Not enough unique speaker profiles (classes) to train a model. Found 0 or 1. Please train at least 2 distinct speakers.")
        return

    # Convert lists to NumPy arrays
    X = np.array(embeddings)
    y = np.array(labels)

    print(f"Found {X.shape[0]} samples for {len(set(labels))} unique speakers.")
    
    # Split data for validation (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Initialize and train the MLPClassifier (Neural Network)
    model = MLPClassifier(
        hidden_layer_sizes=(100, 100),
        max_iter=3000, 
        activation='relu',
        solver='adam',
        random_state=42,
        alpha=0.0005, 
        early_stopping=True,
        n_iter_no_change=100, 
        verbose=True
    )
    
    model.fit(X_train, y_train)

    # Evaluate the model on the test set
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model trained successfully. Test Accuracy: {accuracy:.4f}")

    # Save the trained model
    joblib.dump(model, MODEL_PATH)
    print(f"Trained model saved to {MODEL_PATH}")

if __name__ == "__main__":
    train_speaker_model()