import os
import numpy as np
import librosa
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib 

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Path Settings
REAL_BASE_PATH = "C:/TTS/kss"
FAKE_PATH = "C:/TTS/fake_kss" 

def get_features(file_path):
    try:
        y, sr = librosa.load(file_path, sr=16000)
        y, _ = librosa.effects.trim(y, top_db=30)
        y = librosa.util.normalize(y) 
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
        mfcc_mean = np.mean(mfcc.T, axis=0)
        contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
        contrast_mean = np.mean(contrast.T, axis=0)
        centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
        rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
        zcr = librosa.feature.zero_crossing_rate(y)
        features = np.concatenate([mfcc_mean, contrast_mean, [np.mean(centroid), np.mean(rolloff), np.mean(zcr)]])
        return features
    except: return None

def load_data(limit=1000):
    X, y = [], []
    print("[INFO] Collecting features...")
    real_files = []
    for root, d, files in os.walk(REAL_BASE_PATH):
        for f in files:
            if f.endswith('.wav'): real_files.append(os.path.join(root, f))
            if len(real_files) >= limit: break
        if len(real_files) >= limit: break
    for f in real_files:
        feat = get_features(f)
        if feat is not None: X.append(feat); y.append(0)
    all_fake_files = [f for f in os.listdir(FAKE_PATH) if f.endswith('.wav')][:limit]
    for f_name in all_fake_files:
        f = os.path.join(FAKE_PATH, f_name)
        feat = get_features(f)
        if feat is not None: X.append(feat); y.append(1)
    return np.array(X), np.array(y)

if __name__ == "__main__":
    X_raw, y = load_data(limit=1000)
    indices = np.arange(len(X_raw))
    np.random.shuffle(indices)
    X_raw, y = X_raw[indices], y[indices]
    scaler = StandardScaler()
    X = scaler.fit_transform(X_raw)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = models.Sequential([
        layers.Input(shape=(50,)), 
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.4),
        layers.Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001), 
                  loss='binary_crossentropy', 
                  metrics=['accuracy'])
    print("\n[START] Real training log capture (10 Epochs)...")
    model.fit(X_train, y_train, epochs=10, batch_size=32, validation_data=(X_test, y_test), verbose=1)
    print("\n[DONE] Log capture completed.")
