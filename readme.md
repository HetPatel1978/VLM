# VLM — Vision‑Language Detection Tool

**VLM (Vision‑Language Model)** is a Python‑based project designed for real‑time object detection with support for natural language filtering. The system uses a combination of a visual detector (GroundingDINO) and NLP logic to focus on objects/person features described through text.

> “Here we can basically do a detection, but if you only want to detect a certain person with certain features you can do it with the NLP.”

---

## 📦 Features

* 🔍 Real‑time object detection using GroundingDINO
* 🧠 NLP‑based filtering for specific persons or object features
* 📸 Supports detection from webcam or video file
* 🧩 Modular design for easy extension

---

## 📁 Repository Structure

```text
VLM/
├── GroundingDINO/               # Submodule: GroundingDINO external dependency
├── src/                         # Main source code
├── realtime_detection.py        # Main script for real‑time detection
├── requirements.txt             # Python dependencies
├── .gitignore
├── .gitmodules
└── README.md
```

---

## 🚀 Getting Started

### 🔗 Clone repository (with submodules)

```bash
git clone --recurse-submodules https://github.com/HetPatel1978/VLM.git
cd VLM
```

If you already cloned without submodules:

```bash
git submodule update --init --recursive
```

---

## 🛠️ Setup Environment

Create and activate a Python virtual environment:

```bash
python -m venv venv
# macOS / Linux
source venv/bin/activate
# Windows
venv\Scripts\activate
```

Install required packages:

```bash
pip install -r requirements.txt
```

> ⚠️ If you don’t have a `requirements.txt`, generate one with:

```bash
pip freeze > requirements.txt
```

---

## 🎯 Usage

### 📹 Real‑time Detection (Webcam)

```bash
python realtime_detection.py --source 0
```

### 📹 Detection from Video File

```bash
python realtime_detection.py --source path/to/video.mp4
```

### 📝 NLP‑Based Filtering

Example usage (adjust based on your script's parameters):

```bash
python realtime_detection.py --source 0 --filter "person with red shirt"
```

---

## ⚙️ Configuration (Example Parameters)

| Setting        | Description                                            |
| -------------- | ------------------------------------------------------ |
| `--source`     | Input camera index or video file path                  |
| `--filter`     | Natural language description to filter objects/persons |
| `--confidence` | Minimum detection confidence                           |

*(Update these parameter names based on your actual script.)*

---

## 🧠 Dependency: GroundingDINO

This project uses **GroundingDINO** for open‑set object detection — a model that combines vision and language for flexible detection. The GroundingDINO submodule is included in the repo.

---

## 📦 Requirements

Typical dependencies include:

* Python 3.8+
* PyTorch
* OpenCV
* GroundingDINO dependencies
* NLP libraries (if used)

*(Fill in exact versions once your `requirements.txt` is ready.)*

---

## 🧪 Testing

To test the detection (example):

```bash
python -m unittest
```

*(Update based on your actual test setup.)*

---

## 📝 Contributing

1. Fork this repository
2. Create a feature branch
3. Open a Pull Request with a clear description

---

## 📜 License

Distributed under the MIT License. *(Or your chosen license.)*

---

## ❤️ Acknowledgements

* **GroundingDINO** — Open‑set object detection architecture ([https://arxiv.org/abs/2303.05499](https://arxiv.org/abs/2303.05499))
