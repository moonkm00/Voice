import tensorflow as tf
import numpy as np
import librosa
import soundfile as sf
import os

# 1. 하이퍼파라미터 (학습 때와 동일해야 함)
SR = 22050
N_MELS = 80
MAX_TEXT_LEN = 120
MAX_MEL_LEN = 600
CHARS = " !,.?0123456789가-힣"
CHAR_TO_ID = {c: i + 1 for i, c in enumerate(CHARS)}

def text_to_seq(text):
    seq = [CHAR_TO_ID[c] for c in text if c in CHAR_TO_ID]
    if len(seq) > MAX_TEXT_LEN: seq = seq[:MAX_TEXT_LEN]
    seq = seq + [0] * (MAX_TEXT_LEN - len(seq))
    return np.array([seq])

# 2. 모델 로드
MODEL_PATH = "C:/TTS/final_tts_model.h5"
if not os.path.exists(MODEL_PATH):
    print(f"❌ 모델 파일을 찾을 수 없습니다: {MODEL_PATH}")
    exit()

print("🚀 모델 로딩 중...")
model = tf.keras.models.load_model(MODEL_PATH)

# 3. 음성 생성 함수
def generate_voice(text, output_file="output_test.wav"):
    # 텍스트 변환
    seq = text_to_seq(text)
    
    # Mel-spectrogram 예측
    print(f"🔬 '{text}' 음성 합성 중...")
    pred_mel = model.predict(seq, verbose=0)[0] # (MAX_MEL_LEN, N_MELS)
    
    # 정규화 해제 (-1 ~ 1 -> dB -> Power)
    # 학습 시: mel = (mel + 80) / 80
    mel = pred_mel * 80 - 80
    mel = librosa.db_to_power(mel)
    
    # Mel -> Audio 변환 (Griffin-Lim 알고리즘 사용)
    # mel shape는 (time, n_mels)이므로 .T를 해서 (n_mels, time)으로 전달
    audio = librosa.feature.inverse.mel_to_audio(mel.T, sr=SR)
    
    # 파일 저장
    sf.write(output_file, audio, SR)
    print(f"✅ 생성 완료: {output_file}")

if __name__ == "__main__":
    # 원하는 문구를 입력하세요
    test_text = "안녕하세요 반갑습니다. 지금은 모델 테스트 중입니다."
    generate_voice(test_text)
