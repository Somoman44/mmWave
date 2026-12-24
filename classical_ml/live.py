from LD2410 import *
import time
import logging
import pandas as pd
import numpy as np
from collections import deque
from utils.centroid import get_live_centroid
from pathlib import Path
import joblib
logging.disable(logging.CRITICAL)

radar = LD2410(port='COM3')
radar.enable_engineering_mode()
radar.start()

MODEL_PATH = Path(__file__).resolve().parent / 'models' / 'ld2410_model.pkl'
model = joblib.load(MODEL_PATH)

window_size = 20 
distance_buffer = deque(maxlen=window_size)

activity_map = {1.0: 'standing', 2.0: 'static', 3.0: 'panting', 4.0: 'walking', 5.0: 'punching'}

try:
    while True:
        info,_,_ = radar.get_data()
        if info:
            dist = info[5]
            distance_buffer.append(dist)
            if len(distance_buffer) == window_size:
                dist_series = pd.Series(list(distance_buffer))
                live_velocity = dist_series.diff().mean()
                live_std = dist_series.std()
                live_accel = dist_series.diff().diff().mean()
                live_centroid = get_live_centroid(distance_buffer)
                X_live = pd.DataFrame([[
                    live_velocity if not np.isnan(live_velocity) else 0,
                    live_std,
                    live_accel if not np.isnan(live_accel) else 0,
                    live_centroid
                ]], columns=['velocity', 'std', 'acceleration', 'centroid'])
                prediction = model.predict(X_live)[0]
                confidence = model.predict_proba(X_live).max()
                print(f"Activity: {activity_map[prediction]}, Confidence: {confidence:.2f}", end='\r')
            time.sleep(0.1)
except KeyboardInterrupt:
    radar.stop()
