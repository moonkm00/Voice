import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
import librosa
import matplotlib.pyplot as plt

# 1. 하이퍼파라미터 설정
SR = 22050
N_MELS = 80
BATCH_SIZE = 16
LEARNING_RATE = 1e-3
MAX_TEXT_LEN = 120
MAX_MEL_LEN = 600

# 한글 토크나이저 설정
CHARS = " !,.?0123456789가-힣"
CHAR_TO_ID = {c: i + 1 for i, c in enumerate(CHARS)} # 0은 padding용

def text_to_seq(text):
    return [CHAR_TO_ID[c] for c in text if c in CHAR_TO_ID]

# 2. 데이터 로더 정의
def load_metadata(path):
    with open(path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    data = [line.strip().split('|') for line in lines]
    return data

def preprocess_audio(file_path):
    # 오디오 로드 및 Mel-spectrogram 변환
    y, _ = librosa.load(file_path, sr=SR)
    mel = librosa.feature.melspectrogram(y=y, sr=SR, n_mels=N_MELS)
    mel = librosa.power_to_db(mel, ref=np.max)
    mel = (mel + 80) / 80 # -80dB 기준 정규화
    return mel.T.astype(np.float32)

class KSSGenerator(tf.keras.utils.Sequence):
    def __init__(self, metadata, batch_size):
        self.metadata = metadata
        self.batch_size = batch_size
        
    def __len__(self):
        return len(self.metadata) // self.batch_size
    
    def __getitem__(self, idx):
        batch = self.metadata[idx * self.batch_size : (idx + 1) * self.batch_size]
        texts, mels = [], []
        
        for audio_path, text in batch:
            # 텍스트 처리
            seq = text_to_seq(text)
            if len(seq) > MAX_TEXT_LEN: seq = seq[:MAX_TEXT_LEN]
            seq = seq + [0] * (MAX_TEXT_LEN - len(seq))
            
            # 오디오 처리
            mel = preprocess_audio(audio_path)
            if len(mel) > MAX_MEL_LEN: mel = mel[:MAX_MEL_LEN]
            # Padding
            pad_len = MAX_MEL_LEN - len(mel)
            mel = np.pad(mel, ((0, pad_len), (0, 0)), mode='constant', constant_values=0)
            
            texts.append(seq)
            mels.append(mel)
            
        return np.array(texts), np.array(mels)

# 3. 모델 정의 (간략화된 Tacotron 스타일)
def build_model():
    # Encoder
    input_text = layers.Input(shape=(MAX_TEXT_LEN,))
    emb = layers.Embedding(len(CHARS) + 1, 256)(input_text)
    enc = layers.Bidirectional(layers.LSTM(256, return_sequences=True))(emb)
    enc = layers.Dense(256, activation='relu')(enc)
    
    # Simple Decoder with Attention (Attention은 생략하고 고정 길이 컨텍스트 사용)
    # 실제 Tacotron은 더 복잡하지만, 초기 학습용으로 단순화
    dec = layers.RepeatVector(MAX_MEL_LEN)(layers.GlobalAveragePooling1D()(enc))
    dec = layers.LSTM(512, return_sequences=True)(dec)
    output_mel = layers.Dense(N_MELS, activation='sigmoid')(dec)
    
    model = tf.keras.Model(input_text, output_mel)
    return model

# 4. 학습 시작 루프
if __name__ == "__main__":
    METADATA_PATH = "C:/TTS/metadata.csv"
    if not os.path.exists(METADATA_PATH):
        print("❌ metadata.csv가 없습니다. preprocess_kss.py를 먼저 실행하세요.")
    else:
        metadata = load_metadata(METADATA_PATH)
        # 데이터 분할 (Train: 90%, Val: 10%)
        np.random.shuffle(metadata)
        split_idx = int(len(metadata) * 0.9)
        train_metadata = metadata[:split_idx]
        val_metadata = metadata[split_idx:]
        
        train_gen = KSSGenerator(train_metadata, BATCH_SIZE)
        val_gen = KSSGenerator(val_metadata, BATCH_SIZE)
        
        # 모델 정의 또는 로드
        initial_epoch = 0
        ckpt_dir = "C:/TTS/checkpoints"
        os.makedirs(ckpt_dir, exist_ok=True)
        
        ckpt_files = [f for f in os.listdir(ckpt_dir) if f.endswith('.h5')]
        if ckpt_files:
            ckpt_files.sort()
            latest_ckpt = os.path.join(ckpt_dir, ckpt_files[-1])
            print(f"🔄 최신 체크포인트 발견: {latest_ckpt}")
            try:
                model = tf.keras.models.load_model(latest_ckpt)
                epoch_str = ckpt_files[-1].split('_')[-1].split('.')[0]
                initial_epoch = int(epoch_str)
                print(f"🚀 {initial_epoch} 에포크부터 이어서 학습을 시작합니다.")
            except Exception as e:
                print(f"⚠️ 체크포인트 로드 실패, 새로 시작합니다: {e}")
                model = build_model()
        else:
            model = build_model()

        model.compile(optimizer=tf.keras.optimizers.Adam(LEARNING_RATE), loss='mse')
        print(f"🚀 학습 시작... (학습: {len(train_metadata)}개, 검증: {len(val_metadata)}개, 목표: 5 에포크)")
        
        cp_callback = tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(ckpt_dir, "tts_model_{epoch:02d}.h5"),
            save_weights_only=False,
            save_best_only=True,
            monitor='val_loss'
        )
        
        model.fit(
            train_gen, 
            validation_data=val_gen,
            initial_epoch=initial_epoch, 
            epochs=5, 
            workers=0,
            use_multiprocessing=False,
            callbacks=[cp_callback]
        )
        model.save("C:/TTS/final_tts_model.h5")
        print("💾 5 에포크 학습 완료 및 최종 모델 저장 완료!")
