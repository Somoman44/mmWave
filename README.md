# mmWave Human Activity Recognition (HAR) using LD2410

This project implements a complete pipeline for Real-Time Human Activity Recognition using the HLK-LD2410 mmWave radar sensor. By extracting macro and micro-movement signatures from the sensor's distance and energy readings, the system classifies human activities such as standing, walking, panting, punching, or remaining static.

## 📡 How the LD2410 mmWave Sensor Works

The HLK-LD2410 is a 24GHz Frequency-Modulated Continuous-Wave (FMCW) radar. It works by transmitting a continuous radio wave that sweeps through a range of frequencies. When this wave hits an object, it bounces back to the receiver.

![LD2410 sensor](./images/sensor.png)

* **Distance Calculation:** Because the transmitted frequency is constantly changing, there is a frequency difference (beat frequency) between the transmitted and received signals. This difference is directly proportional to the distance of the object.
* **Movement & Micro-Motions:** The sensor divides the detection range into "distance gates" (bins). It tracks both moving energy (macro-movements like walking) and static energy (micro-movements like breathing/panting) by detecting minute phase shifts in the returning waves (the Doppler effect).

## 🏃‍♂️ Activity Classes Supported

The model is trained to classify the following states:

1. **Standing** (Idle but upright)
2. **Static** (No human presence / completely still)
3. **Panting** (Heavy breathing, capturing micro-movements)
4. **Walking** (Continuous displacement)
5. **Punching** (Rapid, sharp, and sudden macro-movements)

---

## ⚙️ System Workflow: Sensor to Live Application

The architecture is built in four distinct stages, moving from raw hardware signals to a real-time machine learning inference pipeline.

### 1. Data Collection (`data_extraction.py`)

The pipeline begins by interfacing with the LD2410 sensor in Engineering Mode to capture high-resolution data (approx. 10 Hz). Raw data including `Detection_Distance`, `Moving_Energy`, and `Static_Energy` across 9 distance gates are logged into CSV files for each specific activity.

### 2. Signal Processing & Feature Engineering (`notebooks/processing.ipynb`)

Raw distance points are noisy and insufficient for direct classification. A sliding window of **20 time-steps** (~2 seconds of context) is applied to extract temporal and frequency-domain features:

* **Velocity:** The first derivative (difference) of the moving window.
* **Acceleration:** The second derivative, capturing sudden changes (essential for identifying "punching").
* **Standard Deviation (Std):** Represents the overall spread/variance of movement within the time window.
* **Spectral Centroid (FFT):** Calculated using `scipy.fft` in `utils/centroid.py`. It finds the "center of mass" of the frequency spectrum, which is highly effective at identifying rhythmic or cyclic movements like panting and walking.

*(See `images/velocity.png`, `images/acceleration.png`, `images/std.png`, and `images/fft.png` for visual distributions of these features across classes).*

### 3. Model Training (`notebooks/training.ipynb`)

The engineered features are combined into a structured dataset. We utilize an **Extra Trees Classifier** (`n_estimators=90`, `max_depth=10`), which handles non-linear boundaries extremely well while resisting overfitting.

### 4. Real-Time Inference (`live.py`)

For the live application, the sensor stream is continuously read into a `collections.deque` buffer (size 20). Every 0.1 seconds, the buffer computes the rolling velocity, standard deviation, acceleration, and FFT centroid on the fly. These features are fed into the pre-trained `ld2410_model.pkl` to yield a real-time prediction and confidence score.

---

## 📊 Model Statistics & Evaluation

Our Extra Trees Classifier achieved an overall accuracy of **96.2%** on the holdout test set.

### Confusion Matrix

The model demonstrates excellent separability, with minor overlap primarily between high-energy motions (e.g., walking vs. punching).

![Confusion Matrix](./images/confusion.png)

*Performance breakdown across the 5 classes. The strong diagonal indicates highly accurate predictions.*

### Feature Importance

Understanding which features drive the model's decisions is crucial.


![Feature Importance](./images/importance.png)


* **Standard Deviation (std)** is the most dominant feature, effectively separating dynamic actions (walking/punching) from static ones (standing/empty).
* **Spectral Centroid** plays a vital role in distinguishing cyclic patterns (like panting) from random noise.
* **Velocity and Acceleration** help isolate sharp, sudden movements (punching) from steady displacement (walking).

---

## 🚀 How to Run the Project

### Prerequisites

* Python 3.8+
* HLK-LD2410 sensor connected via UART (e.g., CP2102 USB to TTL)

```bash
# 1. Clone the repo and install dependencies
pip install pandas numpy scipy scikit-learn matplotlib seaborn joblib pyserial

# 2. To extract your own training data (Modify COM port in script if needed)
python data_extraction.py 
# (Enter the activity name when prompted)

# 3. Process data and train the model
# Run all cells in notebooks/processing.ipynb, followed by notebooks/training.ipynb

# 4. Run the Live Application
python live.py

```

## 📁 Repository Structure

* `/data/` - Raw CSV collections for each activity.
* `/data_processed/` - Cleaned and feature-engineered dataset (`combined.csv`).
* `/experimentation/` & `/notebooks/` - Jupyter notebooks and scripts for exploratory data analysis, plotting, and model training.
* `/images/` - Graphs and plots of feature distributions and model metrics.
* `/models/` - Serialized ML models (e.g., `ld2410_model.pkl`).
* `/utils/` - Helper modules like `centroid.py` for FFT calculations.
* `live.py` - Main execution script for real-time classification.