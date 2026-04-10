import scipy.io as sio
import numpy as np
from scipy.signal import butter, lfilter
from sklearn.model_selection import train_test_split
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# ---------------- LOAD DATA ---------------- #
data = sio.loadmat('Subject_A_Train.mat')

signal = data['Signal']
flashing = data['Flashing']
stimulus_code = data['StimulusCode']
stimulus_type = data['StimulusType']

print("Signal shape:", signal.shape)

# ---------------- EPOCH EXTRACTION ---------------- #
fs = 240
window = int(0.6 * fs)  # 144 samples

epochs = []
labels = []

for epoch in range(signal.shape[0]):
    for t in range(1, signal.shape[1]):

        if flashing[epoch, t] == 1 and flashing[epoch, t-1] == 0:
            segment = signal[epoch, t:t+window, :]

            if segment.shape[0] == window:
                epochs.append(segment)
                labels.append(stimulus_type[epoch, t])

epochs = np.array(epochs)
labels = np.array(labels)

print("Epochs:", epochs.shape)

# ---------------- PREPROCESSING ---------------- #
def bandpass_filter(data, low=0.1, high=20, fs=240, order=4):
    nyq = 0.5 * fs
    low /= nyq
    high /= nyq
    b, a = butter(order, [low, high], btype='band')
    return lfilter(b, a, data, axis=1)

epochs = bandpass_filter(epochs)

# Downsample (144 → 72)
epochs = epochs[:, ::2, :]

# Normalize
mean = np.mean(epochs, axis=1, keepdims=True)
std = np.std(epochs, axis=1, keepdims=True)
epochs = (epochs - mean) / std

print("After preprocessing:", epochs.shape)

# ---------------- FEATURE EXTRACTION ---------------- #
# Better P300 window (wider)
start = int(0.2 * 72)
end = int(0.6 * 72)

p300_region = epochs[:, start:end, :]
print("P300 region:", p300_region.shape)

# Better features (mean + std)
features = np.concatenate([
    np.mean(p300_region, axis=1),
    np.std(p300_region, axis=1)
], axis=1)

print("Features:", features.shape)

# ---------------- SCALING ---------------- #
scaler = StandardScaler()
X = scaler.fit_transform(features)
y = labels

# ---------------- TRAIN MODEL ---------------- #
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearDiscriminantAnalysis()
model.fit(X_train, y_train)

accuracy = model.score(X_test, y_test)
print("Model accuracy:", accuracy)

# ---------------- CHARACTER PREDICTION ---------------- #
probs = model.predict_proba(X)[:, 1]
stimulus_code_flat = stimulus_code.flatten()

scores = {i: [] for i in range(1, 13)}

for i in range(len(probs)):
    code = stimulus_code_flat[i]
    if code != 0:
        scores[code].append(probs[i])

avg_scores = {k: np.mean(v) if len(v) > 0 else 0 for k, v in scores.items()}

col = max(range(1, 7), key=lambda x: avg_scores[x])
row = max(range(7, 13), key=lambda x: avg_scores[x])

print("Predicted Column:", col)
print("Predicted Row:", row)

matrix = [
    ['A','B','C','D','E','F'],
    ['G','H','I','J','K','L'],
    ['M','N','O','P','Q','R'],
    ['S','T','U','V','W','X'],
    ['Y','Z','1','2','3','4'],
    ['5','6','7','8','9','_']
]

predicted_char = matrix[row-7][col-1]
print("Predicted Character:", predicted_char)

# ---------------- GRAPH ---------------- #
p300_avg = epochs[labels == 1].mean(axis=0)
non_avg = epochs[labels == 0].mean(axis=0)

plt.plot(p300_avg[:, 0], label="P300")
plt.plot(non_avg[:, 0], label="Non-P300")
plt.title("P300 vs Non-P300")
plt.legend()
plt.show()

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

y_pred = model.predict(X_test)

cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()
plt.title("Confusion Matrix")
plt.show()

from sklearn.metrics import roc_curve, auc

y_prob = model.predict_proba(X_test)[:, 1]

fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.plot([0,1], [0,1], linestyle='--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.show()