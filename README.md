# PulmoCouncil

[![Python Version](https://img.shields.io/badge/python-3.8%20%7C%203.9%20%7C%203.10-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=flat&logo=fastapi)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-20232A?style=flat&logo=react&logoColor=61DAFB)](https://react.dev/)
[![TailwindCSS](https://img.shields.io/badge/Tailwind_CSS-38B2AC?style=flat&logo=tailwind-css&logoColor=white)](https://tailwindcss.com/)
[![Textual](https://img.shields.io/badge/Textual-TUI-purple.svg)](https://textual.textualize.io/)

**PulmoCouncil** is a cutting-edge deep learning orchestrator and ensemble framework designed for automated respiratory sound classification. By leveraging an ensemble ("Council") of specialized deep learning member models, the system aggregates predictions using **Mean Average Fusion** to deliver highly accurate diagnoses of respiratory anomalies (e.g., COPD, Healthy, Wheezes, Crackles) from chest audio recordings.

The workspace is equipped with:
*   **Modular Pipeline CLI (`main.py`)**: End-to-end dataset fetching, embedding extraction, classifier training, and evaluation.
*   **Interactive Textual TUI (`tui.py`)**: A multi-threaded terminal console interface to train and monitor models.
*   **Full-Stack Web Workspace (`webapp/`)**: A glassmorphic, responsive React frontend communicating with a high-performance FastAPI backend for real-time file uploads, audio visualization, and interactive diagnostic reports.

---

## Interface Preview

### 1. Analysis Workspace (Audio Upload & Visualization)
The modern web application provides a premium glassmorphic interface where users can drag-and-drop or browse local respiratory audio files (`.wav`). It generates a dynamic waveform visualizer using Wavesurfer.js.

![Audio Entry Screen](assets/Audio%20Entry.jpg)

### 2. The Council Verdict (Ensemble Output & Member Reports)
Upon processing, the system displays the final **Council Verdict** along with the overall confidence score, side-by-side with a detailed breakdown of individual deliberations from each member model.

![Council Verdict Output Screen](assets/Council%20Output.jpg)

---

## System Architecture & "The Council"

PulmoCouncil implements a **consensus-based voting mechanism** where different neural network architectures deliberate on a standardized audio signal:

```
                  [ Input Audio (.wav) ]
                            │
                            ▼
             [ Standardized Audio (16kHz) ]
              ┌─────────────┼─────────────┐
              │             │             │
              ▼             ▼             ▼
       [ PANN-Cnn14 ] [ PANN-KAN ]    [ YAMNet ]
              │             │             │
              ▼             ▼             ▼
         (Probs A)     (Probs B)     (Probs C)
              │             │             │
              └─────────────┼─────────────┘
                            ▼
                [ Mean Average Fusion ]
                            │
                            ▼
                 [ Final Council Verdict ]
```

### 1. Member Architectures
*   **PANN-Cnn14 (`models/pannClassifier.py`)**: Utilizes the Pre-trained Audio Neural Networks (PANNs) CNN14 model to extract deep 6144-dimensional embeddings from audio spectrograms, passed through a multi-layer perceptron (MLP) classification head.
*   **PANN-CNN14-KAN (`models/pannKanClassifier.py`)**: Extracts 6144-dimensional PANN embeddings, but routes them through a **Kolmogorov-Arnold Network (KAN)** classifier instead of a standard MLP. KANs replace fixed linear weight matrices with learnable B-spline activation functions on edges, offering superior representation capacity for complex biological/respiratory waveforms.
*   **YAMNet (`models/yamnetClassifier.py`)**: A lightweight MobileNet-v1 based model pre-trained on AudioSet, extracting 1024-dimensional embeddings before classifying anomalies.

### 2. Aggregation Strategy (Mean Average Fusion)
Rather than a simple majority vote, the orchestrator retrieves the raw probability distribution from each member model, averages the probabilities across all classes, and selects the highest-scoring class as the **Council Verdict**:

$$\text{Fused Score}(C) = \frac{1}{M} \sum_{i=1}^{M} P_i(C)$$

Where $M$ is the number of active Council members, and $P_i(C)$ is the probability of class $C$ assigned by model $i$.

---

## Repository Structure

```
PulmoCouncil/
├── assets/                     # UI Screenshots & media assets
├── preprocessing/              # Audio embedding extractors (PANN, YAMNet)
├── models/                     # Deep learning classifier heads (MLP, KAN)
├── trainers/                   # PyTorch training loops & data loaders
├── inference/                  # Member deliberate engines & Council Orchestrator
├── utils/                      # Dataset downloaders & classification metrics evaluators
├── tui_components/             # Stylesheets (.tcss) and registries for the TUI
├── webapp/
│   ├── backend/                # FastAPI application & server config
│   └── frontend/               # React + Tailwind + Vite client workspace
├── main.py                     # CLI pipeline runner
├── tui.py                      # Textual TUI interface runner
└── requirements.txt            # Python dependencies
```

---

## Getting Started

### 1. Prerequisites & Installation

Ensure you have Python 3.8+ and Node.js (v16+) installed. 

Clone the repository and install the Python dependencies:

```bash
pip install -r requirements.txt
```

> [!NOTE]
> `efficient-kan` is installed directly from its git repository as defined in the requirements.

### 2. Environment Setup
Configure your Hugging Face access token in a `.env` file at the root directory to fetch the **Balanced_ICBHI** respiratory dataset:

```env
HF_TOKEN=your_huggingface_write_or_read_token_here
```

---

## Running the Interfaces

### Option A: Modular Pipeline CLI
Deploy training and evaluation pipelines for individual models using the command line:

```bash
# General usage:
# python main.py [PANN-Cnn14 | PANN-CNN14-KAN | YAMNet]

# Example: Train and evaluate the PANN-KAN model
python main.py PANN-CNN14-KAN
```

### Option B: Interactive Textual TUI
Launch the terminal console dashboard to manage, deploy, and monitor the deep learning training threads dynamically.

```bash
python tui.py
```
*   **Controls**: Use the keyboard/mouse to select a model and click `Deploy Pipeline`.
*   **Exit**: Press `Q`.

### Option C: Full-Stack Web Application (Recommended for Inference)
To upload clinical respiratory audio recordings and inspect ensemble predictions, run the full-stack web application:

1.  **Start the FastAPI Backend**:
    ```bash
    cd webapp/backend
    python app.py
    ```
    The server will spin up on `http://localhost:8000`. You can visit `http://localhost:8000/docs` to inspect the Swagger UI API documentation.

2.  **Start the React Frontend**:
    ```bash
    cd webapp/frontend
    npm install
    npm run dev
    ```
    Open `http://localhost:5173` (or the port specified in terminal) in your browser.

---

## Evaluation & Verification

Upon running a training pipeline via `main.py` or `tui.py`, the system:
1.  Saves the trained model weights under `data/saved/[model_dir]/best_model_weight.pth`.
2.  Saves the feature scalers (`std_scaler.bin`) and encoder labels (`council_classes.npy`).
3.  Generates classification metrics (Precision, Recall, F1-Score, Confusion Matrices) and plots evaluation graphics under the respective model's directory.

---

## License

This project is licensed under the MIT License - see the LICENSE file for details.
