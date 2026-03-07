# SANet
# SANet
An end-to-end system that detects **hidden data in audio streams** by combining **compressed speech analysis** and **deep learning** using advanced neural network architectures.

## 🧩 Architecture & Workflow

![Architecture Diagram](./samples/Architecture.png)
![Workflow Diagram](./samples/workflow.png)

---

## 🎬 Output Results

- 🔹 [Sample Spectrogram Analysis](./samples/output2.png)

---

## 🧩 Features

- Upload compressed audio files (MP3, WAV, etc.) for real-time steganalysis.
- Visual dashboard displaying confidence scores and predicted hidden payload presence.
- Backend integration with:
  - `Librosa` for **audio feature extraction**
  - Custom deep learning models for **steganalysis prediction**

---

## 🧪 Tested Models (Audio Processing + Classification)

We tested various architectures for feature extraction and steganalysis:

| Model Name       | Type            | Status | Notes                                      |
|------------------|-----------------|--------|--------------------------------------------|
| Custom SANet     | Classification  | ✅ Used | High accuracy, scale-aware feature capture |
| ResNet-50        | Classification  | ❌ Exp. | Good accuracy, but computationally heavy   |
| Standard CNN     | Classification  | ❌ Low  | Struggled with compressed audio artifacts  |
| Wav2Vec 2.0      | Feature Extract | ❌ Slow | Overkill for this specific task            |
| RNN / LSTM       | Classification  | ❌ Slow | Training took too long, lower accuracy     |

🧠 **Why We Chose The Custom SANet Architecture?**
🔍 **Scale-Aware**: Better at catching steganographic modifications at different scales.
⚡ **Efficiency**: Faster inference times compared to massive pre-trained transformer models.
📉 **Artifact Handling**: Specifically designed to handle the noise from compressed speech.

---

## 🛠️ Tech Stack

- Frontend: JavaScript + Tailwind CSS
- Backend: Node.js + Express
- Model Server: FastAPI (Python) 
- Audio Processing: Librosa

---

## 🌐 Deployment

| Layer         | Tool / Platform          |
|---------------|--------------------------|
| Frontend      | Vercel                   |
| Backend       | Render                   |

---

## 👨‍💻 Team Members (Alphabetical Order)

- Abhishek Kumar Singh
- Ashritha Rachuri
- Geethika
- Sai Krishna
- Samuel Blessington
- Sowmith Chella


---

## 📂 Folder Structure (Sample)

```bash
/SANet
│
├── /frontend              # React frontend
├── /backend             # Express backend
├── /samples/outputs      # Example detection reports and spectrograms 
└── README.md
