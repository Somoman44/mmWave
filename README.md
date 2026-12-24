# mmWave Human Activity Recognition (HAR) using LD2410

This repository contains a lightweight, end-to-end pipeline to classify human activities in real-time using the HLK-LD2410 24GHz mmWave radar sensor. By extracting macro- and micro-movement signatures from distance and energy gates, the system differentiates between standing, walking, panting, punching, and completely static environments.

### 💡 Why I Built This
The goal of this project was to explore non-invasive ambient sensing for smart homes and medical emergency detection. While traditional computer vision (cameras) can track human activity, they introduce severe privacy concerns in a household setting. I wanted to see if a cheap, highly accessible sensor like the HLK-LD2410 could serve as a viable, privacy-preserving proof of concept for classifying human states using edge machine learning.

### 🛠️ Technical Challenges & Lessons Learned

1. **UART Hardware Interface:** Setting up stable serial communication with the sensor using USB-to-TTL hardware was an initial hurdle, requiring careful debugging of baud rates and pin configurations.
2. **Binary Data Parsing:** Decoding the sensor's raw binary engineering-mode packets stream was highly complex. I resolved this by leveraging Python-based serial streams to smoothly parse frame headers and extract accurate energy gate arrays.
3. **Feature Selection & Engineering:** Identifying which features would actually give the model high separability required extensive research. Standard distance data wasn't enough, which led me to dive into frequency-domain feature engineering (Spectral Centroids) to successfully isolate micro-movements like heavy breathing/panting.
4. **Real-Time Pipeline Latency:** Migrating from offline notebook training to live inference introduced strict timing constraints. While the live script successfully runs predictions on a rolling buffer, optimizing latency and handling edge-case signal noise remains an ongoing, iterative challenge.

---

## 📡 Hardware & Sensor Dynamics

The HLK-LD2410 is a Frequency-Modulated Continuous-Wave (FMCW) radar operating at 24GHz. Instead of relying on raw distance alone, it tracks objects across distinct **distance gates (bins)**.

![LD2410 sensor](./classical_ml/images/sensor.png)

* **Distance:** Calculated via the beat frequency (the difference between the transmitted and received swept-frequency signals).
* **Micro vs. Macro Movements:** The sensor isolates moving energy (large physical displacements like walking) from static energy (micro-movements like breathing or chest walls moving while panting) by measuring phase shifts via the Doppler effect.

### Supported Activity Classes
1. **Standing:** Upright but stationary human presence.
2. **Static:** Completely empty room or zero human motion.
3. **Panting:** Heavy breathing, isolating micro-motion signatures.
4. **Walking:** Continuous physical displacement across distance gates.
5. **Punching:** High-acceleration, rapid, sudden movements.

---

## ⚙️ Architecture & Pipeline

The pipeline is split into four sequential modules, moving from raw UART serial streams to a live machine learning inference loop.



### 1. Data Collection (`classical_ml/data_extraction.py`)
Interfaces with the LD2410 over serial using its raw engineering mode (~10 Hz sampling rate). It captures `Detection_Distance`, `Moving_Energy`, and `Static_Energy` across 9 active distance gates and outputs labeled CSV data.

### 2. Signal Processing & Feature Engineering (`classical_ml/notebooks/processing.ipynb`)
Raw radar reflections are incredibly noisy. To fix this, we apply a sliding window of **20 time-steps** (~2 seconds of context) and derive four temporal and frequency features:
* **Velocity:** First derivative of the moving window.
* **Acceleration:** Second derivative, crucial for detecting sudden impulses like punching.
* **Standard Deviation (Std):** Measures the signal variance and overall movement intensity.
* **Spectral Centroid (FFT):** Calculated using `scipy.fft` inside `classical_ml/utils/centroid.py`. It computes the "center of mass" of the frequency spectrum, which accurately catches rhythmic patterns like walking or panting.

### 3. Model Training (`classical_ml/notebooks/training.ipynb`)
Features are aggregated into a unified dataset. We use an **Extra Trees Classifier** (`n_estimators=90`, `max_depth=10`). This model maps non-linear radar boundaries cleanly and keeps the model lightweight enough for fast local inference.

### 4. Real-Time Inference (`classical_ml/live.py`)
The live application streams raw data directly into a rolling `collections.deque` buffer of size 20. Every 0.1 seconds, the buffer computes the rolling velocity, acceleration, standard deviation, and FFT centroid on the fly, feeding them directly into `ld2410_model.pkl` for immediate classification.

---

## 📊 Evaluation & Metrics

The model achieves a **96.2% overall accuracy** on the holdout test set.

### Confusion Matrix
Most misclassifications occur at the boundary of high-energy motions (e.g., distinguishing a very fast walk from a sudden punch).

![Confusion Matrix](./classical_ml/images/confusion.png)

### Feature Importance

![Feature Importance](./classical_ml/images/importance.png)

* **Standard Deviation (std):** The most critical feature for isolating high-energy, dynamic states (walking/punching) from resting states.
* **Spectral Centroid:** The key differentiator for rhythmic, micro-motion patterns like panting.
* **Velocity & Acceleration:** Vital for pinpointing sharp, high-rate physical changes (punching).

---

## 🚀 Getting Started

### Prerequisites
* Python 3.8+
* An HLK-LD2410 sensor connected to your machine via a USB-to-TTL serial adapter (e.g., CP2102).

### Installation & Run Steps

```bash
# 1. Clone the repository and install dependencies
pip install pandas numpy scipy scikit-learn matplotlib seaborn joblib pyserial

# 2. Collect training data (Ensure you verify your COM/tty port inside the script)
python classical_ml/data_extraction.py

# 3. Process data and train the model
# Open and execute all cells in classical_ml/notebooks/processing.ipynb and classical_ml/notebooks/training.ipynb

# 4. Spin up the real-time inference app
python classical_ml/live.py