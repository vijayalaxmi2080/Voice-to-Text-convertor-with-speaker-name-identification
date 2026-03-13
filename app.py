import os
import diarize
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
# Ensure the uploads folder exists for temporary audio files
os.makedirs(UPLOAD_FOLDER, exist_ok=True) 

@app.route("/", methods=['GET'])
def index():
    """Renders the main web interface."""
    return render_template("index.html")

# The /train endpoint is REMOVED as training is now done via a separate script (train_nn_model.py).

@app.route("/conversation", methods=["POST"])
def conversation():
    """Handles audio upload, diarization, and returns results."""
    try:
        if 'audio' not in request.files:
            return jsonify({"error": "No audio file provided."}), 400
            
        audio = request.files["audio"]
        # Save the audio file from the frontend (usually webm format)
        path = os.path.join(UPLOAD_FOLDER, "conversation.webm")
        audio.save(path)
        
        # Call the diarization function from diarize.py
        result = diarize.diarize_conversation(path)
        
        # Handle the custom error structure returned by diarize.py
        if isinstance(result, list) and len(result) == 1 and result[0].get("speaker") == "Error":
             # Return a 500 status code for internal errors like model not found
             return jsonify(result), 500
             
        return jsonify(result)
    except Exception as e:
        # Catch any unexpected server errors
        return jsonify({"error": f"Internal Server Error: {str(e)}"}), 500

if __name__ == "__main__":
    # Check for the model file before running the server to prompt the user to train.
    if not os.path.exists(diarize.MODEL_PATH):
        print("\n" + "="*70)
        print("!!! ERROR !!! Speaker model (speaker_nn_model.pkl) not found.")
        print("Please run 'python train_nn_model.py' first to train your speakers.")
        print("="*70 + "\n")
    else:
        app.run(host="127.0.0.1", port=8080, debug=True)