import librosa
import numpy as np
import matplotlib
matplotlib.use("Agg")  # ✅ Critical: Prevents Flask crash
import matplotlib.pyplot as plt
import librosa.display
import os
import uuid
import torch

# ✅ Fix: Match the 'results' directory used in app.py
BASE_DIR = os.path.dirname(__file__)
OUTPUT_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def extract_features(filepath):
    """
    Note: This extracts simple features (Tensor shape: 40). 
    This is NOT compatible with the SANet model in inference.py (which needs shapes [1, T, 13] and [1, T, 40]).
    Only use this for simple classifiers, not the deep learning model.
    """
    y, sr = librosa.load(filepath, sr=16000)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    return torch.tensor(np.mean(mfcc, axis=1), dtype=torch.float)

def generate_waveform(filepath):
    y, _ = librosa.load(filepath, sr=16000)
    # ✅ Fix: Convert numpy array to list for JSON serialization
    return y[:700].tolist() 

def generate_spectrogram(filepath):
    y, sr = librosa.load(filepath)
    S = librosa.feature.melspectrogram(y=y, sr=sr)
    S_DB = librosa.power_to_db(S, ref=np.max)

    # Generate unique filename
    filename1 = f"{uuid.uuid4()}_spec.png"
    save_path = os.path.join(OUTPUT_DIR, filename1)

    # Plot and save
    plt.figure(figsize=(6,3))
    librosa.display.specshow(S_DB, sr=sr)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

    # ✅ Fix: Return path compatible with app.py's @app.route("/results/...")
    # Removed filename2 as it was never generated in the original code
    return f"/results/{filename1}"