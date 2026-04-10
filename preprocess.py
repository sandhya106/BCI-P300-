import numpy as np
from scipy.signal import butter, lfilter

def bandpass_filter(data, low=0.1, high=20, fs=240, order=4):
    nyq = 0.5 * fs
    low /= nyq
    high /= nyq
    b, a = butter(order, [low, high], btype='band')
    return lfilter(b, a, data, axis=1)

def preprocess_data(epochs):
    # Filter
    epochs = bandpass_filter(epochs)

    # Take first 156 samples (0–650 ms)
    epochs = epochs[:, :156, :]

    # Downsample → 78
    epochs = epochs[:, ::2, :]

    # Normalize
    mean = np.mean(epochs, axis=1, keepdims=True)
    std = np.std(epochs, axis=1, keepdims=True)
    epochs = (epochs - mean) / std

    return epochs