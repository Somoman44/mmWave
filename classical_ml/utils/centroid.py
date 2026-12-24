import numpy as np
from scipy.fft import fft, fftfreq

def get_live_centroid(window_values):
    N = len(window_values)
    yf = np.abs(fft(np.array(window_values)))[:N//2]
    xf = fftfreq(N, 1)[:N//2]
    if np.sum(yf) != 0:
        return np.sum(xf * yf) / np.sum(yf)
    return 0