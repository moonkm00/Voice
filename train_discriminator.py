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

# 1. 경로 설정
REAL_BASE_PATH = "C:/TTS/kss"
FAKE_PATH = "C:/TTS/fake_kss" 
SAVE_PATH = "C:/TTS/v_guard_classifier.h5"
SCALER_PATH = "C:/TTS/v_guard_scaler.pkl"

def get_features_ultimate(file_path):
    try:
        y, sr = librosa.load(file_path, sr=16000)
        y, _ = librosa.effects.trim(y, top_db=30)
        y = librosa.util.normalize(y) 
        
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
        mfcc_mean = np.mean(mfcc.T, axis=0) # (40,)
        
        contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
        contrast_mean = np.mean(contrast.T, axis=0) # (7,)
        
        centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
        rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
        zcr = librosa.feature.zero_crossing_rate(y)
        
        features = np.concatenate([
            mfcc_mean, contrast_mean,
            [np.mean(centroid), np.mean(rolloff), np.mean(zcr)]
        ])
        return features
    except: return None

def load_data(limit=1000):
    X, y = [], []
    print("[INFO] 특징 수집 중...")
    
    # 진짜 데이터 로드
    real_files = []
    for root, d, files in os.walk(REAL_BASE_PATH):
        for f in files:
            if f.endswith('.wav'): real_files.append(os.path.join(root, f))
            if len(real_files) >= limit: break
        if len(real_files) >= limit: break
    
    for f in real_files:
        feat = get_features_ultimate(f)
        if feat is not None: X.append(feat); y.append(0)

    # 가짜 데이터 로드
    all_fake_files = [f for f in os.listdir(FAKE_PATH) if f.endswith('.wav')]
    # 'tts_new'가 들어간 최신 파일을 우선적으로 정렬
    new_fake_files = [f for f in all_fake_files if f.startswith('tts_new')]
    old_fake_files = [f for f in all_fake_files if not f.startswith('tts_new')]
    
    print(f"[DATA] 발견된 가짜 파일: 최신 {len(new_fake_files)}개, 기존 {len(old_fake_files)}개")
    
    # 최신 파일은 무조건 포함하고 부족한 만큼만 기존 파일에서 채움
    final_fake_list = new_fake_files + old_fake_files[:max(0, limit - len(new_fake_files))]
    
    for f_name in final_fake_list:
        f = os.path.join(FAKE_PATH, f_name)
        feat = get_features_ultimate(f)
        if feat is not None: X.append(feat); y.append(1)
            
    X, y = np.array(X), np.array(y)
    print(f"[DONE] 데이터 수집 완료: 진짜 {np.sum(y==0)}개, 가짜 {np.sum(y==1)}개 (그 중 최신 가짜 {len(new_fake_files)}개)")
    return X, y

if __name__ == "__main__":
    X_raw, y = load_data(limit=1000)
    
    if len(X_raw) < 100:
        print("[ERROR] 데이터 부족.")
    else:
        # 1. 셔플링 (데이터 순서 섞기)
        indices = np.arange(len(X_raw))
        np.random.shuffle(indices)
        X_raw, y = X_raw[indices], y[indices]

        # 2. 스케일링
        scaler = StandardScaler()
        X = scaler.fit_transform(X_raw)
        joblib.dump(scaler, SCALER_PATH)
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # 3. 모델 정의 (BatchNormalization 및 Dropout 강화)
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

        # 학습률을 0.0001로 낮춤 (안정성 강화)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001), 
            loss='binary_crossentropy', 
            metrics=['accuracy']
        )
        
        # 4. 학습 시작
        print("\n[START] [V-Guard] 진짜/가짜 판별 모델 학습 시작 (진동 방지 모드)...")
        early_stop = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=30, restore_best_weights=True)
        
        history = model.fit(
            X_train, y_train, 
            epochs=200, 
            batch_size=32, 
            validation_data=(X_test, y_test), 
            callbacks=[early_stop],
            verbose=1
        )
        
        # 5. 결과 시각화 (Loss 및 Accuracy 듀얼 그래프 생성)
        import matplotlib.pyplot as plt

        plt.figure(figsize=(14, 6))
        
        # 5-1. Loss 그래프
        plt.subplot(1, 2, 1)
        plt.plot(history.history['loss'], label='Training Loss', color='#1f77b4')
        plt.plot(history.history['val_loss'], label='Validation Loss', color='#ff7f0e')
        plt.title('V-Guard Model: Loss Curve', fontsize=14)
        plt.xlabel('Epochs', fontsize=12)
        plt.ylabel('Loss', fontsize=12)
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.6)

        # 5-2. Accuracy 그래프
        plt.subplot(1, 2, 2)
        plt.plot(history.history['accuracy'], label='Train Accuracy', color='#1f77b4')
        plt.plot(history.history['val_accuracy'], label='Validation Accuracy', color='#ff7f0e')
        plt.title('V-Guard Model: Accuracy Curve', fontsize=14)
        plt.xlabel('Epochs', fontsize=12)
        plt.ylabel('Accuracy', fontsize=12)
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.6)
        
        # 그래프 저장
        plt.savefig('C:/TTS/learning_curve.png')
        print("\n[GRAPH] 학습 곡선 그래프가 저장되었습니다: C:/TTS/learning_curve.png")
        # plt.show() # 로컬 환경이라면 그래프 창을 띄울 수도 있습니다.

        model.save(SAVE_PATH)
        print(f"[SAVE] 판별 모델 및 스케일러 저장 완료: {SAVE_PATH}")
