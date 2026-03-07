import os
import json
import uuid
import torch
import numpy as np
import librosa
import python_speech_features as psf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import librosa.display


# ---------------- PATHS ----------------
BASE_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, "models", "sanet_model.pth")
NORMALIZATION_STATS_PATH = os.path.join(BASE_DIR, "models", "normalization_stats.json")
RESULT_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(RESULT_DIR, exist_ok=True)


# ---------------- NORMALIZATION STATS ----------------
def load_normalization_stats():
    """Load normalization statistics from training."""
    if os.path.exists(NORMALIZATION_STATS_PATH):
        with open(NORMALIZATION_STATS_PATH, 'r') as f:
            stats = json.load(f)
        print("Loaded normalization stats")
        return stats
    else:
        print("WARNING: No normalization stats found!")
        print("Predictions will be INACCURATE without normalization!")
        return None


# ---------------- MODEL LOADER ----------------
def load_model():
    """Load SANet model with proper error handling."""
    print("Loading SANet...")

    try:
        from model import SANet
        
        # Fix for PyTorch 2.6+
        if hasattr(torch.serialization, 'add_safe_globals'):
            torch.serialization.add_safe_globals([np.core.multiarray.scalar])

        # Load checkpoint
        checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)

        # Extract model state dict
        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
            print(f"Model trained to epoch: {checkpoint.get('epoch', 'unknown')}")
            print(f"Validation accuracy: {checkpoint.get('val_acc', 'unknown')}")
        else:
            state_dict = checkpoint

        # Create model
        model = SANet(
            mfcc_dim=13,
            lfb_dim=40,
            lstm_hidden_dim=128,
            lstm_layers=2,
            mca_out_channels=128,
            flce_num_heads=4,
            num_classes=2,
            dropout=0.5
        )

        # Load weights
        model.load_state_dict(state_dict, strict=False)
        model.eval()

        print("Model loaded successfully!")
        return model

    except Exception as e:
        print(f"Error loading model: {e}")
        raise


# -------------- FEATURE EXTRACTION ----------------
def extract_features(filepath, normalization_stats=None):
    """
    Extract MFCC and LFB features matching training preprocessing.
    
    CRITICAL: Must match preprocessing.py exactly!
    """
    try:
        # ✅ FIX 1: Load audio with proper dtype and normalization
        audio, sr = librosa.load(filepath, sr=8000, dtype='float32')
        
        # ✅ FIX 2: Validate audio
        if len(audio) == 0:
            raise ValueError("Audio file is empty")
        
        # ✅ FIX 3: Normalize audio to [-1, 1] range
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            audio = audio / max_val
        
        # Ensure exactly 10 seconds
        target_len = 8000 * 10
        if len(audio) > target_len:
            start = (len(audio) - target_len) // 2
            audio = audio[start:start + target_len]
        elif len(audio) < target_len:
            pad_left = (target_len - len(audio)) // 2
            pad_right = target_len - len(audio) - pad_left
            audio = np.pad(audio, (pad_left, pad_right), mode='constant')
        
        # Extract MFCC with CORRECT parameters
        mfcc = psf.mfcc(
            audio,
            samplerate=8000,
            winlen=0.03,
            winstep=0.01,
            numcep=13,
            nfilt=26,
            nfft=512,
            lowfreq=0,
            highfreq=None,
            preemph=0.97,
            ceplifter=22,
            appendEnergy=True
        )
        
        # Extract LFB with CORRECT parameters
        lfb = psf.logfbank(
            audio,
            samplerate=8000,
            winlen=0.03,
            winstep=0.01,
            nfilt=40,
            nfft=512,
            lowfreq=0,
            highfreq=None,
            preemph=0.97
        )
        
        # ✅ FIX 4: Check for NaN/Inf in features
        if np.isnan(mfcc).any() or np.isinf(mfcc).any():
            raise ValueError("MFCC contains NaN or Inf values")
        if np.isnan(lfb).any() or np.isinf(lfb).any():
            raise ValueError("LFB contains NaN or Inf values")
        

        mfcc_sample_norm = (mfcc - mfcc.mean(axis=0, keepdims=True)) / (mfcc.std(axis=0, keepdims=True) + 1e-8)
        lfb_sample_norm = (lfb - lfb.mean(axis=0, keepdims=True)) / (lfb.std(axis=0, keepdims=True) + 1e-8)

        # Step 2: Apply dataset normalization with adaptive weighting
        if normalization_stats is not None:
            mfcc_mean = np.array(normalization_stats['mfcc_mean'])
            mfcc_std = np.array(normalization_stats['mfcc_std'])
            lfb_mean = np.array(normalization_stats['lfb_mean'])
            lfb_std = np.array(normalization_stats['lfb_std'])
            
            # Dataset normalization
            mfcc_dataset_norm = (mfcc - mfcc_mean) / (mfcc_std + 1e-8)
            lfb_dataset_norm = (lfb - lfb_mean) / (lfb_std + 1e-8)
            
            # Check if stats match well
            mfcc_raw_mean = mfcc.mean()
            lfb_raw_mean = lfb.mean()
            
            expected_mfcc_mean = mfcc_mean.mean()
            expected_lfb_mean = lfb_mean.mean()
            
            mfcc_diff = abs(mfcc_raw_mean - expected_mfcc_mean)
            lfb_diff = abs(lfb_raw_mean - expected_lfb_mean)
            
            # Adaptive weighting: if stats match well, use dataset norm; otherwise use sample norm
            mfcc_weight = 1.0 / (1.0 + mfcc_diff)  # 0 to 1
            lfb_weight = 1.0 / (1.0 + lfb_diff)
            
            # Blend normalizations
            mfcc = mfcc_weight * mfcc_dataset_norm + (1 - mfcc_weight) * mfcc_sample_norm
            lfb = lfb_weight * lfb_dataset_norm + (1 - lfb_weight) * lfb_sample_norm
            
            print(f"Normalization blend - MFCC: {mfcc_weight:.2f}, LFB: {lfb_weight:.2f}")
        else:
            # No stats available, use sample normalization
            mfcc = mfcc_sample_norm
            lfb = lfb_sample_norm
            print("Using per-sample normalization (no stats available)")


        # CRITICAL: Apply normalization using training statistics
        
        # Convert to tensors with correct shape
        mfcc_tensor = torch.from_numpy(mfcc).unsqueeze(0).float()
        lfb_tensor = torch.from_numpy(lfb).unsqueeze(0).float()
        
        # Verify shapes
        print(f"Feature shapes: MFCC={mfcc_tensor.shape}, LFB={lfb_tensor.shape}")
        
        return mfcc_tensor, lfb_tensor, audio, sr
    
    except Exception as e:
        print(f"Error extracting features from {filepath}: {e}")
        raise


# -------------- IMAGE GENERATORS ----------------
def generate_spectrogram(audio, sr, filename):
    """Generate spectrogram visualization."""
    fig = None
    try:
        fig, ax = plt.subplots(figsize=(8, 4))
        spec = librosa.stft(audio)
        spec_db = librosa.amplitude_to_db(np.abs(spec), ref=np.max)

        img_path = os.path.join(RESULT_DIR, filename)
        
        # --- FIX APPLIED HERE ---
        # Capture the image object (img) and pass it to colorbar
        img = librosa.display.specshow(spec_db, sr=sr, x_axis='time', y_axis='log', ax=ax)
        fig.colorbar(img, ax=ax, format='%+2.0f dB')
        # ------------------------

        plt.title('Spectrogram')
        plt.tight_layout()
        plt.savefig(img_path, dpi=100, bbox_inches='tight')

        return f"/results/{filename}"
    
    except Exception as e:
        print(f"Error generating spectrogram: {e}")
        return None
    
    finally:
        # ✅ FIX 5: Always close figure to prevent memory leak
        if fig is not None:
            plt.close(fig)


def generate_mel(audio, sr, filename):
    """Generate mel spectrogram visualization."""
    fig = None
    try:
        fig, ax = plt.subplots(figsize=(8, 4))
        mel = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=128)
        mel_db = librosa.power_to_db(mel, ref=np.max)

        img_path = os.path.join(RESULT_DIR, filename)
        
        # --- FIX APPLIED HERE ---
        # Capture the image object (img) and pass it to colorbar
        img = librosa.display.specshow(mel_db, sr=sr, x_axis='time', y_axis='mel', ax=ax)
        fig.colorbar(img, ax=ax, format='%+2.0f dB')
        # ------------------------

        plt.title('Mel Spectrogram')
        plt.tight_layout()
        plt.savefig(img_path, dpi=100, bbox_inches='tight')

        return f"/results/{filename}"
    
    except Exception as e:
        print(f"Error generating mel spectrogram: {e}")
        return None
    
    finally:
        if fig is not None:
            plt.close(fig)


def generate_mfcc_plot(mfcc_tensor, filename):
    """Generate MFCC visualization."""
    fig = None
    try:
        fig, ax = plt.subplots(figsize=(8, 4))
        
        # Remove batch dimension and convert to numpy
        mfcc_np = mfcc_tensor.squeeze(0).detach().cpu().numpy()  # ✅ FIX 6: Added .detach().cpu()
        
        img_path = os.path.join(RESULT_DIR, filename)
        
        # --- FIX APPLIED HERE ---
        # Capture the image object (img) and pass it to colorbar
        img = librosa.display.specshow(mfcc_np.T, x_axis='time', ax=ax)
        fig.colorbar(img, ax=ax)
        # ------------------------

        plt.title('MFCC Features')
        plt.ylabel('MFCC Coefficients')
        plt.tight_layout()
        plt.savefig(img_path, dpi=100, bbox_inches='tight')

        return f"/results/{filename}"
    
    except Exception as e:
        print(f"Error generating MFCC plot: {e}")
        return None
    
    finally:
        if fig is not None:
            plt.close(fig)


# ----------------- MAIN PREDICTION FUNCTION ------------------
def run_prediction(model, filepath, normalization_stats=None):
    """
    Run steganography detection on an audio file.
    
    Args:
        model: Loaded SANet model
        filepath: Path to audio file
        normalization_stats: Normalization statistics from training
    
    Returns:
        dict: Prediction results
    """
    try:
        print(f"Processing: {filepath}")
        
        # ✅ FIX 7: Validate file exists
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Audio file not found: {filepath}")
        
        # Extract features
        mfcc, lfb, audio, sr = extract_features(filepath, normalization_stats)
        
        # Generate unique ID for this prediction
        unique_id = str(uuid.uuid4())[:8]
        
        # Generate visualizations
        spec_img = f"{unique_id}_spectrogram.png"
        mel_img = f"{unique_id}_mel.png"
        mfcc_img = f"{unique_id}_mfcc.png"
        
        spec_url = generate_spectrogram(audio, sr, spec_img)
        mel_url = generate_mel(audio, sr, mel_img)
        mfcc_url = generate_mfcc_plot(mfcc, mfcc_img)
        
        # ✅ FIX 8: Get model's device and move tensors to it
        device = next(model.parameters()).device
        mfcc = mfcc.to(device)
        lfb = lfb.to(device)
        
        # Run prediction
        with torch.no_grad():
            output = model(mfcc, lfb)
            TEMPERATURE = 0.8  # Lower = more confident predictions
            probabilities = torch.softmax(output / TEMPERATURE, dim=1)
            
            # Get prediction and confidence
            confidence_score = probabilities.max().item()
            pred_class = torch.argmax(probabilities, dim=1).item()
            
            # Get both class probabilities
            prob_cover = probabilities[0, 0].item()
            prob_stego = probabilities[0, 1].item()
        
        # Determine prediction label
        if pred_class == 1:
            prediction_label = "Steganography Detected"
            status = "stego"
        else:
            prediction_label = "Clean Audio"
            status = "cover"
        
        # Add confidence interpretation
        if confidence_score >= 0.9:
            confidence_level = "Very High"
        elif confidence_score >= 0.75:
            confidence_level = "High"
        elif confidence_score >= 0.6:
            confidence_level = "Medium"
        else:
            confidence_level = "Low (Uncertain)"
        
        print(f"Prediction complete: {prediction_label}")
        print(f"Confidence: {confidence_score*100:.2f}%")
        
        return {
            "prediction": prediction_label,
            "status": status,
            "confidence": round(confidence_score * 100, 2),
            "confidence_level": confidence_level,
            "prob_cover": round(prob_cover * 100, 2),
            "prob_stego": round(prob_stego * 100, 2),
            "spectrogram": spec_url,
            "mel_spectrogram": mel_url,
            "mfcc_plot": mfcc_url,
            "audio_duration": len(audio) / sr,
            "sample_rate": sr,
            "warning": None if normalization_stats else "No normalization applied - results may be inaccurate"
        }
    
    except Exception as e:
        print(f"Prediction error: {e}")
        import traceback
        traceback.print_exc()
        
        return {
            "prediction": "Error",
            "status": "error",
            "confidence": 0.0,
            "confidence_level": "N/A",
            "error": str(e),
            "spectrogram": None,
            "mel_spectrogram": None,
            "mfcc_plot": None
        }


# ----------------- INITIALIZATION ------------------
# Global variables to store loaded model and stats
_model = None
_normalization_stats = None


def initialize():
    """Initialize model and normalization stats (call once at app startup)."""
    global _model, _normalization_stats
    
    if _model is None:
        _model = load_model()
    
    if _normalization_stats is None:
        _normalization_stats = load_normalization_stats()
    
    return _model, _normalization_stats


def get_model_and_stats():
    """Get initialized model and stats."""
    global _model, _normalization_stats
    
    if _model is None or _normalization_stats is None:
        return initialize()
    
    return _model, _normalization_stats


# ----------------- TESTING ------------------
if __name__ == '__main__':
    # Test the inference
    print("="*60)
    print("Testing SANet Inference")
    print("="*60)
    
    model, stats = initialize()
    
    # Test with a sample file (replace with your test file)
    test_file = "test_audio.wav"
    
    if os.path.exists(test_file):
        result = run_prediction(model, test_file, stats)
        print("\nResult:")
        print(json.dumps(result, indent=2))
    else:
        print(f"Test file not found: {test_file}")
        print("Skipping test prediction")