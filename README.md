# ⚽ Football Player Detection

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://streamlit.io/)

A professional, real-time football player and ball detection system powered by YOLOv8 and Streamlit. This project provides a user-friendly interface to detect players and footballs in video streams or uploaded files with high accuracy.

---

## 📖 Table of Contents
- [Features](#features)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Configuration](#configuration)
- [Requirements](#requirements)
- [Contributing](#contributing)
- [License](#license)
- [Acknowledgements](#acknowledgements)

---

## ✨ Features
- **Real-time Detection:** Process video streams and uploaded files in real-time.
- **YOLOv8 Powered:** Utilizes the state-of-the-art YOLOv8 model for high-precision detection.
- **Interactive UI:** A sleek Streamlit-based dashboard for easy configuration and visualization.
- **Adjustable Parameters:** Fine-tune confidence and IoU thresholds on the fly.
- **Performance Monitoring:** Integrated FPS counter to monitor processing speed.
- **Scalable:** Easy to adapt for other sports or object detection tasks.

---

## 🛠 Tech Stack
- **Framework:** [Streamlit](https://streamlit.io/)
- **Deep Learning:** [Ultralytics YOLOv8](https://ultralytics.com/) & [UltralyticsPLUS](https://github.com/fcakyon/ultralyticsplus)
- **Computer Vision:** [OpenCV](https://opencv.org/)
- **Programming Language:** Python 3.10
- **Model Hosting:** [Hugging Face](https://huggingface.co/)

---

## 📂 Project Structure
```text
football_player_detection/
├── deploy/
│   ├── app.py              # Main Streamlit application
│   ├── load_model.py       # YOLO model loading and processing logic
│   └── __pycache__/        
├── football_detection.ipynb # Research and training notebook
├── install.txt             # Initial dependency list
├── requirements.txt         # Pinned project dependencies
├── video.mp4               # Sample video for testing
└── README.md                # Project documentation
```

---

## 🚀 Installation

### 1. Clone the Repository
```bash
git clone https://github.com/MahmouddSalama/football_player_detection.git
cd football_player_detection
```

### 2. Set Up Environment
It is recommended to use a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows use `venv\Scripts\activate`
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 💻 Usage

To run the Streamlit application:

```bash
streamlit run deploy/app.py
```

1. **Upload a video:** Use the sidebar to upload a football match clip (`.mp4`, `.avi`, etc.).
2. **Start Detection:** Click the **🚀 Start Detection** button.
3. **Configure:** Adjust the **Confidence** and **IoU** thresholds in the sidebar for optimal results.
4. **Stop:** Use the **⏹️ Stop Detection** button to end the session.

---

## ⚙️ Configuration
The application allows dynamic tuning via the sidebar:
- **Confidence Threshold:** The minimum probability required for a detection to be considered valid.
- **IoU Threshold:** Intersection over Union threshold used for Non-Maximum Suppression (NMS) to eliminate duplicate boxes.

---

## 📋 Requirements
- Python 3.10+
- Camera (for webcam feed support)
- Internet connection (for initial model download from Hugging Face)

---

## 🤝 Contributing
Contributions are welcome! Please follow these steps:
1. Fork the Project.
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`).
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`).
4. Push to the Branch (`git push origin feature/AmazingFeature`).
5. Open a Pull Request.

---

## 📄 License
Distributed under the MIT License. See `LICENSE` for more information.

---

## 🙌 Acknowledgements
- [Ultralytics](https://github.com/ultralytics/ultralytics) for the YOLOv8 implementation.
- [Hugging Face](https://huggingface.co/) for model hosting.
- [Streamlit](https://streamlit.io/) for the amazing web framework.
- Special thanks to the open-source community for providing the football player detection datasets.

---
Developed by [Mahmoud Gado](https://github.com/MahmouddSalama)
