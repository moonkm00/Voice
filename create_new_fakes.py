import tensorflow as tf
import numpy as np
import librosa
import soundfile as sf
import os
import random

# 1. 설정
SR = 22050
N_MELS = 80
MAX_TEXT_LEN = 120
MAX_MEL_LEN = 600
CHARS = " !,.?0123456789가-힣"
CHAR_TO_ID = {c: i + 1 for i, c in enumerate(CHARS)}

MODEL_PATH = "C:/TTS/final_tts_model.h5"
METADATA_PATH = "C:/TTS/metadata.csv"
SAVE_DIR = "C:/TTS/fake_kss"
os.makedirs(SAVE_DIR, exist_ok=True)

def text_to_seq(text):
    seq = [CHAR_TO_ID[c] for c in text if c in CHAR_TO_ID]
    if len(seq) > MAX_TEXT_LEN: seq = seq[:MAX_TEXT_LEN]
    seq = seq + [0] * (MAX_TEXT_LEN - len(seq))
    return np.array([seq])

# 2. 모델 로드
print("🚀 최신 TTS 모델 로드 중...")
model = tf.keras.models.load_model(MODEL_PATH)

# 3. 메타데이터에서 텍스트 샘플 가져오기
with open(METADATA_PATH, 'r', encoding='utf-8') as f:
    lines = f.readlines()
    texts = [line.strip().split('|')[1] for line in lines]

# 4. 100개의 새로운 가짜 음성 생성
NUM_SAMPLES = 100
sample_texts = random.sample(texts, min(NUM_SAMPLES, len(texts)))

print(f"🎤 {NUM_SAMPLES}개의 최신형 가짜 음성 생성을 시작합니다...")

for i, text in enumerate(sample_texts):
    seq = text_to_seq(text)
    pred_mel = model.predict(seq, verbose=0)[0]
    
    # Mel -> Audio 변환
    mel = pred_mel * 80 - 80
    mel = librosa.db_to_power(mel)
    audio = librosa.feature.inverse.mel_to_audio(mel.T, sr=SR)
    
    # 파일 저장 (파일명에 tts_new 접두사 추가)
    file_name = f"tts_new_{i:03d}.wav"
    save_path = os.path.join(SAVE_DIR, file_name)
    sf.write(save_path, audio, SR)
    
    if (i+1) % 10 == 0:
        print(f"⌛ {i+1}/{NUM_SAMPLES} 생성 완료...")

print(f"✅ 가짜 데이터 보강 완료! 저장 위치: {SAVE_DIR}")
