# 🦁 Wildlife Detection and Monitoring using SSD

> An AI-powered wildlife monitoring system developed to detect animals in real time using a custom-trained SSD model, with optional COCO SSD support for additional animal classes.

---

## 📌 Overview

**Wildlife Detection and Monitoring using SSD** is a desktop application developed using Python and computer vision techniques to identify wildlife from a webcam feed or uploaded images.

The application uses a **custom-trained SSD model** for detecting trained wildlife species. An optional **COCO SSD** model can be enabled to detect additional built-in animal classes such as elephants, giraffes, and zebras.

The system provides live detection statistics, confidence scores, automatic logging, sound alerts, and an intuitive graphical user interface.

---

## ✨ Features

- 🦁 Real-time wildlife detection using webcam
- 🖼️ Animal detection from uploaded images
- 🎯 Custom-trained SSD model
- 🌍 Optional COCO SSD model support
- 📊 Live detection statistics
- ⚡ FPS and inference time display
- 📝 Automatic CSV detection logging
- 🔊 Jungle sound alerts
- 💻 User-friendly desktop interface

---

# 🖥️ Application

## Dashboard

<p align="center">
<img src="assets/dashboard.png" width="900">
</p>

---

## Live Detection

<p align="center">
<img src="assets/detection.png" width="900">
</p>

---

# ⚙️ System Workflow

```text
                 Webcam / Image
                       │
                       ▼
             Image Preprocessing
                       │
                       ▼
            Custom SSD Detection
                       │
             Detect Wildlife Species
                       │
        ┌──────────────┴──────────────┐
        │                             │
        ▼                             ▼
   COCO SSD Disabled          COCO SSD Enabled
 (Custom Model Only)      (Additional Animal Classes)
        │                             │
        └──────────────┬──────────────┘
                       ▼
             Display Detection Results
                       │
          ┌────────────┴────────────┐
          ▼                         ▼
      CSV Logging             Sound Alerts
```

---

# 🛠️ Technologies Used

| Category | Technology |
|----------|------------|
| Programming Language | Python |
| Deep Learning | SSD |
| Computer Vision | OpenCV |
| GUI | Tkinter |
| Image Processing | Pillow |
| Numerical Computing | NumPy |

---

# 📂 Project Structure

```text
Wildlife-Detection-and-Monitoring-using-SSD/
│
├── JungleWildlifeApp.py
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
│
├── models/
│   └── best.pt
│
├── assets/
│   ├── dashboard.png
│   └── detection.png
│
├── sample_images/
│   ├── elephant.jpg
│   └── tiger.jpg
│
└── sounds/
    └── jungle.wav
```

---

# 🚀 Installation

Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Wildlife-Detection-and-Monitoring-using-SSD.git
```

Move into the project folder

```bash
cd Wildlife-Detection-and-Monitoring-using-SSD
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the application

```bash
python JungleWildlifeApp.py
```

---

# 🎮 How to Use

1. Launch the application.
2. Click **Start Webcam** for real-time detection.
3. Upload an image for image-based detection.
4. Enable **COCO SSD Models** to detect additional animal classes.
5. Export detection logs as CSV if required.

---

# 📊 Output

The application displays:

- Animal name
- Confidence score
- Bounding boxes
- FPS
- Inference time
- Detection statistics
- Detection history

---

# 🔮 Future Enhancements

- Edge AI deployment
- ESP32 camera integration
- Mobile application
- Cloud dashboard
- GPS-based wildlife monitoring
- TensorFlow Lite optimization

---

# 👩‍💻 Author

**Aashritha Raghu Prasad**

Bachelor of Engineering (Electrical and Electronics Engineering)

---

# 📜 License

This project is licensed under the MIT License.