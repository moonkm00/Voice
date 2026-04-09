import os
import streamlit as st
import tensorflow as tf
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
import joblib 

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# 페이지 설정
st.set_page_config(page_title="V-Guard Forensic Admin", page_icon="🛡️", layout="wide")

# 프리미엄 스타일링
st.markdown("""
<style>
    .main { background: #0b1120; color: #ffffff; } 
    [data-testid="stMetricValue"] { color: #ffffff !important; font-size: 2.5rem !important; font-weight: 700 !important; }
    [data-testid="stMetricLabel"] { color: #cbd5e1 !important; font-size: 1.1rem !important; }
    .stMetric { background: #1e293b; border-radius: 12px; padding: 20px; border: 1px solid #334155; }
    
    .card { 
        padding: 25px; 
        border-radius: 15px; 
        border-left: 8px solid; 
        background-color: #1a202c !important; 
        color: #f8fafc !important; 
        margin-bottom: 20px;
    }
    .card h2 { font-size: 1.8rem !important; font-weight: 800 !important; margin-bottom: 5px; }
    .card p { font-size: 1.1rem !important; color: #e2e8f0 !important; }
</style>
""", unsafe_allow_html=True)

# 리소스 로드 함수
@st.cache_resource
def load_vguard_resources():
    # 현재 스크립트 파일(app.py)이 있는 위치를 기준으로 절대 경로 구성
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(BASE_DIR, 'model', 'v_guard_classifier.h5')
    scaler_path = os.path.join(BASE_DIR, 'model', 'v_guard_scaler.pkl')
    
    model = None
    scaler = None
    
    try:
        if os.path.exists(model_path):
            model = tf.keras.models.load_model(model_path)
        else:
            st.error(f"모델 파일을 찾을 수 없습니다: {model_path}")
            
        if os.path.exists(scaler_path):
            scaler = joblib.load(scaler_path)
        else:
            st.error(f"스케일러 파일을 찾을 수 없습니다: {scaler_path}")
            
    except Exception as e:
        st.error(f"리소스 로드 중 오류 발생: {e}")
        
    return model, scaler

def extract_and_scale(uploaded_file, scaler_model):
    uploaded_file.seek(0)
    y, sr = librosa.load(uploaded_file, sr=16000)
    y, _ = librosa.effects.trim(y, top_db=30)
    y = librosa.util.normalize(y)
    
    # 특징 추출 (50D)
    mfcc = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40).T, axis=0)
    contrast = np.mean(librosa.feature.spectral_contrast(y=y, sr=sr).T, axis=0)
    centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
    rolloff = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))
    zcr = np.mean(librosa.feature.zero_crossing_rate(y))
    
    combined = np.concatenate([mfcc, contrast, [centroid, rolloff, zcr]])
    return scaler_model.transform(combined.reshape(1, -1))

# 메인 모델 로드
model, scaler = load_vguard_resources()

# --- 사이드바 메뉴 ---
with st.sidebar:
    st.title("🛡️ V-Guard Menu")
    menu = st.radio(
        "분석 모드를 선택하세요",
        ["🔍 실시간 탐지 시스템", "📊 데이터 분석 리포트", "📈 모델 성능 및 검증"],
        index=0
    )
    st.markdown("---")
    st.info("V-Guard Forensic Engine v1.0")

# --- 메인 컨텐츠 ---
if menu == "🔍 실시간 탐지 시스템":
    st.title("🔍 실시간 보이스 피싱 탐지 엔진")
    st.markdown("---")
    uploaded_file = st.file_uploader("검사할 음성 파일(.wav, .mp3)을 업로드하세요", type=['wav', 'mp3'])
    
    if uploaded_file:
        c1, c2 = st.columns([1, 1], gap="large")
        with c1:
            st.markdown("#### 🔊 Input Signal")
            st.audio(uploaded_file)
            y, sr = librosa.load(uploaded_file, sr=16000)
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.set_facecolor('#0f172a'); fig.patch.set_facecolor('#0f172a')
            librosa.display.waveshow(y, sr=sr, ax=ax, color='#38bdf8')
            ax.set_title("Time Domain Waveform", color='white')
            st.pyplot(fig)
            
        with c2:
            st.markdown("#### 🔬 Forensic Report")
            if model and scaler:
                feats = extract_and_scale(uploaded_file, scaler)
                prob = model.predict(feats, verbose=0)[0][0]
                is_fake = prob > 0.5
                conf = prob * 100 if is_fake else (1 - prob) * 100
                
                if is_fake:
                    st.markdown(f"""<div class="card" style="border-color: #ef4444;"><h2 style="color: #ef4444;">🚨 위험: 가짜 감지 (FAKE)</h2><p>보이스 합성 및 디지털 아티팩트가 발견되었습니다.</p></div>""", unsafe_allow_html=True)
                else:
                    st.markdown(f"""<div class="card" style="border-color: #22c55e;"><h2 style="color: #22c55e;">✅ 안전: 진짜 목소리 (REAL)</h2><p>자연스러운 음성 파라미터가 확인되었습니다.</p></div>""", unsafe_allow_html=True)
                
                m1, m2 = st.columns(2)
                m1.metric("판별 신뢰도", f"{conf:.1f}%")
                m2.metric("Raw Score", f"{prob:.4f}")
            else:
                st.error("분석 모델을 로드할 수 없습니다.")

elif menu == "📊 데이터 분석 리포트":
    st.title("📊 음향 특징량 상관관계 및 분포 분석")
    st.markdown("---")
    t2_c1, t2_c2 = st.columns(2)
    
    with t2_c1:
        st.markdown("#### 🌡️ 특징 상관관계 히트맵 (Correlation)")
        if os.path.exists("picture/correlation_heatmap.png"):
            st.image("picture/correlation_heatmap.png", use_container_width=True)
        
        st.markdown("#### 📉 오차 행렬 분석 (Confusion Matrix)")
        if os.path.exists("picture/confusion_matrix.png"):
            st.image("picture/confusion_matrix.png", use_container_width=True)
            
    with t2_c2:
        st.markdown("#### 🧬 클래스별 음향 특징 분포 비교")
        if os.path.exists("picture/feature_distribution.png"):
            st.image("picture/feature_distribution.png", use_container_width=True)

elif menu == "📈 모델 성능 및 검증":
    st.title("📈 딥러닝 모델 학습 과정 및 정밀 검증")
    st.markdown("---")
    t3_c1, t3_c2 = st.columns(2)
    
    with t3_c1:
        st.markdown("#### 📈 모델 학습 곡선 (Learning Curve)")
        if os.path.exists("picture/learning_curve.png"):
            st.image("picture/learning_curve.png", use_container_width=True)
        
        st.markdown("#### ⚖️ 실제값 VS 예측값 차트 (Actual vs Predicted)")
        if os.path.exists("actual_vs_predicted.png"):
            st.image("actual_vs_predicted.png", use_container_width=True)
            
    with t3_c2:
        st.markdown("#### 📂 ROC 분석 (ROC Curve Analysis)")
        if os.path.exists("picture/roc_curve.png"):
            st.image("picture/roc_curve.png", use_container_width=True)
            st.info("AUC(Area Under Curve) 점수가 1.0에 가까울수록 모델의 변별력이 완벽함을 의미합니다.")