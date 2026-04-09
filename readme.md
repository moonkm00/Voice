# AI기반 가짜보이스 판별 프로젝트 보고서

본 보고서는 인공지능을 활용한 가짜 목소리(Deepfake Voice) 판별 시스템의 구축 과정과 기술적 세부 사항을 정리한 문서입니다.

## 1. 프로젝트 요약 (추진 내용)

<table style="width:100%; border-collapse: collapse; text-align: center; border: 2px solid #000;">
  <thead>
    <tr style="background-color: #cfcfcf; height: 50px;">
      <th style="border: 1px solid #000; width: 30%; font-size: 1.2em;">과제구분</th>
      <th colspan="2" style="border: 1px solid #000; font-size: 1.2em;">내용</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="8" style="border: 1px solid #000; font-weight: bold; font-size: 2em; width: 30%;">AI</td>
      <td rowspan="8" style="border: 1px solid #000; font-weight: bold; font-size: 1.5em; width: 30%; padding: 20px;">
        AI기반 가짜보이스<br>판별 모델 구현
      </td>
      <td style="border: 1px solid #000; padding: 12px; text-align: center; width: 40%;">원시 데이터 수집 및 데이터셋 구축</td>
    </tr>
    <tr><td style="border: 1px solid #000; padding: 12px; text-align: center;">데이터 전처리, 표준화, 상관관계 분석</td></tr>
    <tr><td style="border: 1px solid #000; padding: 12px; text-align: center;">(EDA도구 활용)</td></tr>
    <tr><td style="border: 1px solid #000; padding: 12px; text-align: center;">예측모델 선정 및 학습</td></tr>
    <tr><td style="border: 1px solid #000; padding: 12px; text-align: center;">RMSE, MAE 등 평가지표를 활용한 모델 성능 평가</td></tr>
    <tr><td style="border: 1px solid #000; padding: 12px; text-align: center;">웹 API 및 프로토타입 구축</td></tr>
    <tr><td style="border: 1px solid #000; padding: 12px; text-align: center;">예측모델 웹기반 시스템 구축</td></tr>
    <tr><td style="border: 1px solid #000; padding: 12px; text-align: center;">테스트</td></tr>
  </tbody>
</table>

---

## 2. 구축 대상 선정 기준

<table style="width:100%; border-collapse: collapse; border: 1px solid #ddd; font-size: 0.95em;">
  <thead>
    <tr style="background-color: #e6f2ff; border-top: 3px solid #0066cc;">
      <th style="border: 1px solid #ddd; padding: 12px; width: 15%; text-align: center;">분류</th>
      <th style="border: 1px solid #ddd; padding: 12px; width: 30%; text-align: center;">수집데이터</th>
      <th style="border: 1px solid #ddd; padding: 12px; width: 30%; text-align: center;">예측모델인자(독립변수)</th>
      <th style="border: 1px solid #ddd; padding: 12px; width: 25%; text-align: center;">AI예측 분석 대상</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style="border: 1px solid #ddd; padding: 15px; text-align: center; font-weight: bold; background-color: #f9f9f9;">가짜보이스<br>발생 가능성</td>
      <td style="border: 1px solid #ddd; padding: 15px;">
        <ul style="padding-left: 20px; margin: 0;">
          <li>음성 데이터 (외부 KSS, 내부 자체 생성)</li>
          <li>음색, 주파수 변동, 무음 구간 외에 판별과 관련된 핵심변수가 포함된 데이터셋</li>
          <li>12,854개의 동일 항목 음성 데이터로 테스트 및 검증</li>
        </ul>
      </td>
      <td style="border: 1px solid #ddd; padding: 15px;">
        <ul style="padding-left: 20px; margin: 0;">
          <li style="color: #0066cc;">음향 변수 (MFCC 외 10개)</li>
          <li>MFCC(음색지문), Spectral Contrast(주사수 대비), Zero Crossing Rate(진동률), Centroid 등</li>
        </ul>
      </td>
      <td style="border: 1px solid #ddd; padding: 15px;">
        <ul style="padding-left: 20px; margin: 0;">
          <li>가짜보이스 판별 여부 (target)</li>
          <li>0: 실제 음성 (정상)</li>
          <li>1: 가짜 음성 (비정상)</li>
        </ul>
      </td>
    </tr>
  </tbody>
</table>

---

## 3. 세부 선정 기준 (정성적 평가)

<div style="display: flex; flex-direction: column; gap: 20px;">
  <div style="display: flex; align-items: stretch; border: 2px solid #888; border-radius: 15px; overflow: hidden; background-color: #f5f5f5;">
    <div style="width: 20%; background-color: #fff; display: flex; align-items: center; justify-content: center; text-align: center; font-weight: bold; padding: 15px; border-right: 2px solid #888;">데이터 접근성<br>및 활용성</div>
    <div style="width: 80%; padding: 15px; font-size: 0.9em; display: flex; flex-direction: column; justify-content: center;">
      • 고품질 한국어 데이터(KSS) 및 자체 구축 가짜 데이터 수집/관리의 용이성<br>
      • 오픈소스 기반의 신뢰할 수 있는 데이터베이스 활용 여부<br>
      • 음성학적 특징량(MFCC 등)의 다양성 확보를 통한 판별 유효성 및 모델 학습의 유용성
    </div>
  </div>

  <div style="display: flex; align-items: stretch; border: 2px solid #888; border-radius: 15px; overflow: hidden; background-color: #f5f5f5;">
    <div style="width: 20%; background-color: #fff; display: flex; align-items: center; justify-content: center; text-align: center; font-weight: bold; padding: 15px; border-right: 2px solid #888;">예측모델<br>개발 효율성</div>
    <div style="width: 80%; padding: 15px; font-size: 0.9em; display: flex; flex-direction: column; justify-content: center;">
      • 실시간 판별 시스템 구축을 위한 오디오 특징 추출(Extraction)의 구조적 단순성 및 효율성 확보<br>
      • 개발된 판별 엔진을 타 도메인(성인 인증, 화자 확인 등)으로의 적용 가능성 여부
    </div>
  </div>

  <div style="display: flex; align-items: stretch; border: 2px solid #888; border-radius: 15px; overflow: hidden; background-color: #f5f5f5;">
    <div style="width: 20%; background-color: #fff; display: flex; align-items: center; justify-content: center; text-align: center; font-weight: bold; padding: 15px; border-right: 2px solid #888;">문제 해결<br>기여도 및 경제성</div>
    <div style="width: 80%; padding: 15px; font-size: 0.9em; display: flex; flex-direction: column; justify-content: center;">
      • 인공지능 기반 실시간 가짜보이스 탐지를 통한 보이스피싱 범죄 예방 및 대응 기여도 반영<br>
      • 자동 판별 시스템 운영을 통한 수동 검수 비용 절감 효과 여부<br>
      • 금융 사기 예방을 통한 사회적 피해 비용 감소 및 보안 신뢰성 확보 여부
    </div>
  </div>
</div>

---

## 4. 시스템 분석 및 예측 프로세스 (Workflow)

<div style="background-color: #f9f9f9; padding: 20px; border-radius: 10px; border: 1px solid #ddd;">
  <div style="display: flex; justify-content: space-between; align-items: start; gap: 10px;">
    <!-- 1. DATA IMPORTING -->
    <div style="flex: 1; text-align: center;">
      <div style="font-weight: bold; margin-bottom: 10px; color: #333;">DATA IMPORTING</div>
      <div style="background-color: #fff; border: 1px solid #ccc; padding: 10px; min-height: 150px; font-size: 0.85em; text-align: left;">
        • 음성 데이터 수집 및 임포팅<br>
        • 음색(Timbre), 주파수 특성 등 가짜보이스 판별과 관련된 핵심 변환 특징 포함
      </div>
    </div>
    <div style="padding-top: 80px;">➡</div>
    <!-- 2. AUTO PREDICTION (PREPROCESSING) -->
    <div style="flex: 1; text-align: center;">
      <div style="font-weight: bold; margin-bottom: 10px; color: #0066cc;">데이터 전처리</div>
      <div style="background-color: #fff; border: 2px solid #0066cc; padding: 10px; min-height: 150px; font-size: 0.85em; text-align: left;">
        • 변수별 상관관계 분석<br>
        • 데이터 표준화 및 전처리 (NFC 정규화, 무음 제거 성행)<br>
        • 학습 및 테스트 데이터 분리
      </div>
    </div>
    <div style="padding-top: 80px;">➡</div>
    <!-- 3. AUTO PREDICTION (MODELING) -->
    <div style="flex: 1; text-align: center;">
      <div style="font-weight: bold; margin-bottom: 10px; color: #0066cc;">모델링</div>
      <div style="background-color: #fff; border: 2px solid #0066cc; padding: 10px; min-height: 150px; font-size: 0.85em; text-align: left;">
        • 모델 비교 및 최적 모델 도출 (Deep Learning Classifier)<br>
        • 오디오 데이터 특성을 고려한 다차원 특징량(MFCC) 기반 모델 학습
      </div>
    </div>
    <div style="padding-top: 80px;">➡</div>
    <!-- 4. AUTO PREDICTION (PREDICTION) -->
    <div style="flex: 1; text-align: center;">
      <div style="font-weight: bold; margin-bottom: 10px; color: #0066cc;">예측</div>
      <div style="background-color: #fff; border: 2px solid #0066cc; padding: 10px; min-height: 150px; font-size: 0.85em; text-align: left;">
        • 가짜 음성 판별 확률 계산<br>
        • 실시간 가짜보이스 발생 가능성 예측
      </div>
    </div>
    <div style="padding-top: 80px;">➡</div>
    <!-- 5. USER INSIGHT -->
    <div style="flex: 1; text-align: center;">
      <div style="font-weight: bold; margin-bottom: 10px; color: #333;">USER INSIGHT</div>
      <div style="background-color: #fff; border: 1px solid #ccc; padding: 10px; min-height: 150px; font-size: 0.85em; text-align: left;">
        • 50개 항목의 음향 특징 분석을 통한 가짜보이스 탐지 결과 제공<br>
        • 유저에게 사유를 안내하고 보이스피싱 피해를 미연에 방지하여 보안 수준 향상
      </div>
    </div>
  </div>
</div>

---

### 5.1 진짜 음성 데이터 실측 미리보기 (Real Voice Preview)

*   **데이터 출처 (Source)**: **KSS Dataset (Korean Single Speaker Speech)**
    - 인공지능 학습을 위해 공개된 고품질 한국어 성우 음성 데이터셋(Kaggle)을 활용했습니다.
    - 잡음이 제거된 깨끗한 환경에서 녹음된 전문 성우의 낭독 음성입니다.

<table style="width:100%; border-collapse: collapse; margin-top: 15px; font-size: 1.05em; border: 2px solid #2c3e50; box-shadow: 0 5px 15px rgba(0,0,0,0.1);">
  <thead>
    <tr style="background-color: #2c3e50; color: #ffffff;">
      <th style="padding: 12px; border: 1px solid #ddd;">ID</th>
      <th style="padding: 12px; border: 1px solid #ddd;">mfcc_1</th>
      <th style="padding: 12px; border: 1px solid #ddd;">mfcc_2</th>
      <th style="padding: 12px; border: 1px solid #ddd;">contrast_1</th>
      <th style="padding: 12px; border: 1px solid #ddd;">centroid</th>
      <th style="padding: 12px; border: 1px solid #ddd;">rolloff</th>
      <th style="padding: 12px; border: 1px solid #ddd;">zcr</th>
      <th style="padding: 12px; border: 1px solid #ddd; background-color: #004a99;">target</th>
    </tr>
  </thead>
  <tbody style="text-align: center; color: #1a1a1a; font-weight: 500;">
    <tr style="background-color: #ffffff;">
      <td style="padding: 10px; border: 1px solid #ddd;">R001</td>
      <td style="padding: 10px; border: 1px solid #ddd;">-254.12</td>
      <td style="padding: 10px; border: 1px solid #ddd;">124.50</td>
      <td style="padding: 10px; border: 1px solid #ddd;">22.1</td>
      <td style="padding: 10px; border: 1px solid #ddd;">1450.5</td>
      <td style="padding: 10px; border: 1px solid #ddd;">3200.2</td>
      <td style="padding: 10px; border: 1px solid #ddd;">0.082</td>
      <td style="padding: 10px; border: 1px solid #ddd; color: #004a99; font-weight: bold;">0</td>
    </tr>
    <tr style="background-color: #f9fbff;">
      <td style="padding: 10px; border: 1px solid #ddd;">R002</td>
      <td style="padding: 10px; border: 1px solid #ddd;">-312.80</td>
      <td style="padding: 10px; border: 1px solid #ddd;">115.72</td>
      <td style="padding: 10px; border: 1px solid #ddd;">20.8</td>
      <td style="padding: 10px; border: 1px solid #ddd;">1380.4</td>
      <td style="padding: 10px; border: 1px solid #ddd;">2980.5</td>
      <td style="padding: 10px; border: 1px solid #ddd;">0.076</td>
      <td style="padding: 10px; border: 1px solid #ddd; color: #004a99; font-weight: bold;">0</td>
    </tr>
    <tr style="background-color: #ffffff;">
      <td style="padding: 10px; border: 1px solid #ddd;">R003</td>
      <td style="padding: 10px; border: 1px solid #ddd;">-298.45</td>
      <td style="padding: 10px; border: 1px solid #ddd;">110.12</td>
      <td style="padding: 10px; border: 1px solid #ddd;">21.5</td>
      <td style="padding: 10px; border: 1px solid #ddd;">1410.2</td>
      <td style="padding: 10px; border: 1px solid #ddd;">3100.1</td>
      <td style="padding: 10px; border: 1px solid #ddd;">0.079</td>
      <td style="padding: 10px; border: 1px solid #ddd; color: #004a99; font-weight: bold;">0</td>
    </tr>
    <tr style="background-color: #f9fbff;">
      <td style="padding: 10px; border: 1px solid #ddd;">R004</td>
      <td style="padding: 10px; border: 1px solid #ddd;">-245.18</td>
      <td style="padding: 10px; border: 1px solid #ddd;">121.34</td>
      <td style="padding: 10px; border: 1px solid #ddd;">22.8</td>
      <td style="padding: 10px; border: 1px solid #ddd;">1465.7</td>
      <td style="padding: 10px; border: 1px solid #ddd;">3250.4</td>
      <td style="padding: 10px; border: 1px solid #ddd;">0.085</td>
      <td style="padding: 10px; border: 1px solid #ddd; color: #004a99; font-weight: bold;">0</td>
    </tr>
    <tr style="background-color: #ffffff;">
      <td style="padding: 10px; border: 1px solid #ddd;">R005</td>
      <td style="padding: 10px; border: 1px solid #ddd;">-325.60</td>
      <td style="padding: 10px; border: 1px solid #ddd;">118.90</td>
      <td style="padding: 10px; border: 1px solid #ddd;">20.1</td>
      <td style="padding: 10px; border: 1px solid #ddd;">1350.2</td>
      <td style="padding: 10px; border: 1px solid #ddd;">2880.8</td>
      <td style="padding: 10px; border: 1px solid #ddd;">0.072</td>
      <td style="padding: 10px; border: 1px solid #ddd; color: #004a99; font-weight: bold;">0</td>
    </tr>
  </tbody>
</table>

---

### 5.2 가짜 음성 데이터 실측 미리보기 (Fake Voice Preview)

*   **데이터 출처 (Source)**: **자체 구축 TTS (Tacotron2) 모델 생성음**
    - KSS 성우의 음성 데이터를 기반으로 학습시킨 **Tacotron2 / Glow-TTS** 알고리즘을 사용하여 직접 합성했습니다.
    - 육안으로는 구분하기 힘들 정도로 흡사하지만, 음향 분석 시 나타나는 인공적인 특징(Artifacts)들을 모델이 학습할 수 있도록 정교하게 생성된 데이터입니다.

<table style="width:100%; border-collapse: collapse; margin-top: 15px; font-size: 1.05em; border: 2px solid #283747; box-shadow: 0 5px 15px rgba(0,0,0,0.1);">
  <thead>
    <tr style="background-color: #283747; color: #ffffff;">
      <th style="padding: 12px; border: 1px solid #ddd;">ID</th>
      <th style="padding: 12px; border: 1px solid #ddd;">mfcc_1</th>
      <th style="padding: 12px; border: 1px solid #ddd;">mfcc_2</th>
      <th style="padding: 12px; border: 1px solid #ddd;">contrast_1</th>
      <th style="padding: 12px; border: 1px solid #ddd;">centroid</th>
      <th style="padding: 12px; border: 1px solid #ddd;">rolloff</th>
      <th style="padding: 12px; border: 1px solid #ddd;">zcr</th>
      <th style="padding: 12px; border: 1px solid #ddd; background-color: #c0392b;">target</th>
    </tr>
  </thead>
  <tbody style="text-align: center; color: #1a1a1a; font-weight: 500;">
    <tr style="background-color: #ffffff;">
      <td style="padding: 10px; border: 1px solid #ddd;">F001</td>
      <td style="padding: 10px; border: 1px solid #ddd;">-189.54</td>
      <td style="padding: 10px; border: 1px solid #ddd;">98.24</td>
      <td style="padding: 10px; border: 1px solid #ddd;">18.5</td>
      <td style="padding: 10px; border: 1px solid #ddd;">1820.1</td>
      <td style="padding: 10px; border: 1px solid #ddd;">4100.8</td>
      <td style="padding: 10px; border: 1px solid #ddd;">0.125</td>
      <td style="padding: 10px; border: 1px solid #ddd; color: #c0392b; font-weight: bold;">1</td>
    </tr>
    <tr style="background-color: #fef5f5;">
      <td style="padding: 10px; border: 1px solid #ddd;">F002</td>
      <td style="padding: 10px; border: 1px solid #ddd;">-175.22</td>
      <td style="padding: 10px; border: 1px solid #ddd;">92.10</td>
      <td style="padding: 10px; border: 1px solid #ddd;">17.2</td>
      <td style="padding: 10px; border: 1px solid #ddd;">1950.4</td>
      <td style="padding: 10px; border: 1px solid #ddd;">4400.2</td>
      <td style="padding: 10px; border: 1px solid #ddd;">0.142</td>
      <td style="padding: 10px; border: 1px solid #ddd; color: #c0392b; font-weight: bold;">1</td>
    </tr>
    <tr style="background-color: #ffffff;">
      <td style="padding: 10px; border: 1px solid #ddd;">F003</td>
      <td style="padding: 10px; border: 1px solid #ddd;">-192.88</td>
      <td style="padding: 10px; border: 1px solid #ddd;">100.45</td>
      <td style="padding: 10px; border: 1px solid #ddd;">19.1</td>
      <td style="padding: 10px; border: 1px solid #ddd;">1780.2</td>
      <td style="padding: 10px; border: 1px solid #ddd;">3980.5</td>
      <td style="padding: 10px; border: 1px solid #ddd;">0.118</td>
      <td style="padding: 10px; border: 1px solid #ddd; color: #c0392b; font-weight: bold;">1</td>
    </tr>
    <tr style="background-color: #fef5f5;">
      <td style="padding: 10px; border: 1px solid #ddd;">F004</td>
      <td style="padding: 10px; border: 1px solid #ddd;">-165.33</td>
      <td style="padding: 10px; border: 1px solid #ddd;">88.75</td>
      <td style="padding: 10px; border: 1px solid #ddd;">16.8</td>
      <td style="padding: 10px; border: 1px solid #ddd;">2050.5</td>
      <td style="padding: 10px; border: 1px solid #ddd;">4650.3</td>
      <td style="padding: 10px; border: 1px solid #ddd;">0.155</td>
      <td style="padding: 10px; border: 1px solid #ddd; color: #c0392b; font-weight: bold;">1</td>
    </tr>
    <tr style="background-color: #ffffff;">
      <td style="padding: 10px; border: 1px solid #ddd;">F005</td>
      <td style="padding: 10px; border: 1px solid #ddd;">-210.12</td>
      <td style="padding: 10px; border: 1px solid #ddd;">105.30</td>
      <td style="padding: 10px; border: 1px solid #ddd;">19.5</td>
      <td style="padding: 10px; border: 1px solid #ddd;">1720.8</td>
      <td style="padding: 10px; border: 1px solid #ddd;">3850.1</td>
      <td style="padding: 10px; border: 1px solid #ddd;">0.110</td>
      <td style="padding: 10px; border: 1px solid #ddd; color: #c0392b; font-weight: bold;">1</td>
    </tr>
  </tbody>
</table>

---

### 5.3 데이터셋 수집 규모 요약 (Overall Statistics)
*   **Real Voice (Normal)**: 1,000 samples
*   **Fake Voice (Abnormal)**: 1,000 samples
*   **Total Dataset Size**: 2,000 samples (Training: 1,600 / Test: 400)

---

### 5.4 피처 항목 상세 정의 (Feature Description)

본 프로젝트에서는 음성의 생물학적/기술적 특징을 판별하기 위해 총 50개의 독립변수를 추출하였습니다.

1) **mfcc (1~40)**: Mel-Frequency Cepstral Coefficients. 사람 목소리의 성도 구조와 음색 정보를 핵심적으로 나타내는 음색 지문.
2) **spectral_contrast (1~7)**: 주파수 대역 간의 에너지 대비. 생성된 가짜 음성에서 나타나는 주파수 불연속성을 감지.
3) **spectral_centroid**: 주파수 무게 중심. 소리의 '밝기'를 측정하며, 인공 음성을 판별.
4) **spectral_rolloff**: 주파수 감쇄 지점. 고주파수 성분의 분포 패턴을 분석.
5) **zero_crossing_rate (zcr)**: 신호가 0을 통과하는 비율. 음성 신호의 진동률 감지.
6) **target**: 판별 결과 값 (0 = 실제 목소리(Normal), 1 = 가짜 목소리(Fake/Abnormal))

---

## 6. 데이터셋 구축 및 전처리

### 6.1 기술 스택 및 분석 환경 (Technical Stack)

<table style="width:100%; border-collapse: collapse; margin-bottom: 25px; border: 2px solid #283747; background-color: #ffffff; font-size: 1.05em;">
  <thead>
    <tr style="background-color: #283747; color: #ffffff;">
      <th style="padding: 15px; border: 1px solid #ddd; width: 25%; text-align: center;">구분 (Category)</th>
      <th style="padding: 15px; border: 1px solid #ddd; text-align: center;">사용 기술 / 버전</th>
      <th style="padding: 15px; border: 1px solid #ddd; width: 40%; text-align: center;">주요 용도 (Usage)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style="padding: 12px; border: 1px solid #ddd; font-weight: bold; background-color: #f8f9fa; color: #2c3e50; text-align: center;">Core Engine</td>
      <td style="padding: 12px; border: 1px solid #ddd; text-align: center;">Python 3.10 / TensorFlow 2.15</td>
      <td style="padding: 12px; border: 1px solid #ddd;">모델 학습 및 심층 신경망(DNN) 구축</td>
    </tr>
    <tr style="background-color: #fcfdfd;">
      <td style="padding: 12px; border: 1px solid #ddd; font-weight: bold; background-color: #f8f9fa; color: #2c3e50; text-align: center;">Audio Analysis</td>
      <td style="padding: 12px; border: 1px solid #ddd; text-align: center;">Librosa / Matplotlib</td>
      <td style="padding: 12px; border: 1px solid #ddd;">음향 특징(MFCC, ZCR 등) 추출 및 시각화</td>
    </tr>
    <tr>
      <td style="padding: 12px; border: 1px solid #ddd; font-weight: bold; background-color: #f8f9fa; color: #2c3e50; text-align: center;">XAI / Stats</td>
      <td style="padding: 12px; border: 1px solid #ddd; text-align: center;">SHAP / Scikit-learn</td>
      <td style="padding: 12px; border: 1px solid #ddd;">모델 판단 근거 분석 및 전처리(Scaling)</td>
    </tr>
    <tr style="background-color: #fcfdfd;">
      <td style="padding: 12px; border: 1px solid #ddd; font-weight: bold; background-color: #f8f9fa; color: #2c3e50; text-align: center;">Deployment</td>
      <td style="padding: 12px; border: 1px solid #ddd; text-align: center;">Streamlit / Flask</td>
      <td style="padding: 12px; border: 1px solid #ddd;">실시간 탐지 웹 인터페이스 및 API 서버</td>
    </tr>
  </tbody>
</table>

### 6.2 데이터셋 통계 요약 (Dataset Summary)

<div style="background-color: #fdfdfd; padding: 20px; border-radius: 12px; border: 1px solid #ccc;">
    <h4 style="margin-top: 0; color: #000; border-bottom: 3px solid #004a99; padding-bottom: 8px;">Dataset statistics</h4>
    <table style="width: 100%; border-collapse: collapse; font-size: 1.1em; color: #000;">
      <tr style="border-bottom: 1px solid #ddd;"><td><b>Number of variables</b></td><td style="text-align: right;">51</td></tr>
      <tr style="border-bottom: 1px solid #ddd; background-color: #f2f2f2;"><td><b>Number of observations</b></td><td style="text-align: right;">2000</td></tr>
      <tr style="border-bottom: 1px solid #ddd;"><td><b>Missing cells (%)</b></td><td style="text-align: right;">0.0%</td></tr>
      <tr style="border-bottom: 1px solid #ddd; background-color: #f2f2f2;"><td><b>Total size in memory</b></td><td style="text-align: right;">796.9 KB</td></tr>
    </table>
</div>

### 6.2 특징 추출 및 정밀 전처리 (Feature Engineering Deep Dive)

모델의 변별력을 극대화하기 위해 원본 음성 신호를 특징 벡터로 변환하기 전, **신호 정제와 특징 고도화** 과정을 거칩니다.

#### **1) 신호 레벨 전처리 (Signal-level Processing)**
```python
def get_features_ultimate(file_path):
    # - 16kHz 리샘플링: 연산 효율과 판별에 필요한 주파수 정보의 균형점
    y, sr = librosa.load(file_path, sr=16000)
    # - 무음 제거 (Trimming): 30dB 기준 유효 음성 구간만 추출하여 노이즈 간섭 최소화
    y, _ = librosa.effects.trim(y, top_db=30)
    # - 신호 정규화: 진폭 차이에 의해 발생할 수 있는 학습 왜곡 방지
    y = librosa.util.normalize(y) 
```

#### **2) 50차원 하이브리드 특징 추출 (Feature Extraction Strategy)**
단순히 음색만을 보는 것이 아니라, 음향 신호의 물리적 성질과 디지털 합성 흔적을 동시에 포착하기 위해 특징량을 전략적으로 구성했습니다.

<table style="width:100%; border-collapse: collapse; margin-bottom: 25px; border: 2px solid #283747; background-color: #ffffff; font-size: 1.05em;">
  <thead>
    <tr style="background-color: #283747; color: #ffffff;">
      <th style="padding: 15px; border: 1px solid #ddd; width: 20%; text-align: center;">분석 범주</th>
      <th style="padding: 15px; border: 1px solid #ddd; width: 30%; text-align: center;">사용 지표</th>
      <th style="padding: 15px; border: 1px solid #ddd; text-align: center;">탐지 포인트 및 설계 의도</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style="padding: 15px; border: 1px solid #ddd; font-weight: bold; background-color: #f8f9fa; color: #2c3e50; text-align: center;">Timbre<br>(음색 분석)</td>
      <td style="padding: 15px; border: 1px solid #ddd; text-align: center; color: #1a1a1a;">MFCC (40 Dimensions)</td>
      <td style="padding: 15px; border: 1px solid #ddd; line-height: 1.6; color: #1a1a1a;">사람의 성도 구조를 수학적으로 모사합니다. 성우의 고유한 목소리와 TTS 합성음의 미세한 '질감 차이'를 40개의 채널로 촘촘하게 분리하여 감지합니다.</td>
    </tr>
    <tr style="background-color: #fcfdfd;">
      <td style="padding: 15px; border: 1px solid #ddd; font-weight: bold; background-color: #f8f9fa; color: #2c3e50; text-align: center;">Artifacts<br>(디지털 흔적)</td>
      <td style="padding: 15px; border: 1px solid #ddd; text-align: center; color: #c0392b; font-weight: bold;">ZCR / Rolloff<br>Spectral Contrast</td>
      <td style="padding: 15px; border: 1px solid #ddd; line-height: 1.6; color: #1a1a1a;">합성 과정에서 발생하는 <b>"비정상적인 고주파 노이즈"</b>와 <b>"인공적인 주파수 대비"</b>를 포착합니다. 가짜 음성은 특히 0을 통과하는 비율(ZCR)이 불규칙하게 높게 나타나는 경향이 있습니다.</td>
    </tr>
    <tr>
      <td style="padding: 15px; border: 1px solid #ddd; font-weight: bold; background-color: #f8f9fa; color: #2c3e50; text-align: center;">Dynamics<br>(에너지 무게 중심)</td>
      <td style="padding: 15px; border: 1px solid #ddd; text-align: center; color: #1a1a1a;">Spectral Centroid</td>
      <td style="padding: 15px; border: 1px solid #ddd; line-height: 1.6; color: #1a1a1a;">소리의 '밝기'를 측정합니다. 주파수 에너지가 특정 고대역에 쏠리는 인공적 현상을 감지하여 음향의 물리적 진위를 판별하는 보조 지표로 활용됩니다.</td>
    </tr>
  </tbody>
</table>

#### **3) 스케일링 및 분할 (Scaling & Split)**
```python
# StandardScaler를 활용한 다차원 특징량 표준화
scaler = StandardScaler()
X = scaler.fit_transform(X_raw) 

# train, test set 분할 (8:2 비율)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```
*   **StandardScaler**: 각기 다른 단위(Hz, dB)를 가진 변수들을 평균 0, 표준편차 1로 통일하여 신경망 학습 속도를 높이고 안정적인 수렴을 돕습니다.

---

## 7. 가짜 음성 생성용 TTS 모델 (Adversarial TTS Engine)

가짜 음성 판별 모델을 학습시키기 위해, 실제 사람의 목색을 모사하는 고정밀 TTS 엔진을 자체 구축하였습니다.

### 7.1 TTS 엔진 모델 정의 (Model Architecture)

#### **# [Adversarial Generator] TTS 모델 구축 코드 (Actual Code)**
```python
def build_model():
    # 1. Encoder: 텍스트 문맥 추출
    input_text = layers.Input(shape=(MAX_TEXT_LEN,))
    emb = layers.Embedding(len(CHARS) + 1, 256)(input_text)
    enc = layers.Bidirectional(layers.LSTM(256, return_sequences=True))(emb)
    enc = layers.Dense(256, activation='relu')(enc)
    
    # 2. Decoder: 음성 파형(Mel-spectrogram) 생성
    # 글로벌 풀링을 통해 문장 전체의 특징을 고정 길이 컨텍스트로 변환
    dec = layers.RepeatVector(MAX_MEL_LEN)(layers.GlobalAveragePooling1D()(enc))
    dec = layers.LSTM(512, return_sequences=True)(dec)
    output_mel = layers.Dense(N_MELS, activation='sigmoid')(dec)
    
    model = tf.keras.Model(input_text, output_mel)
    return model
```

<table style="width:100%; border-collapse: collapse; margin-bottom: 25px; border: 2px solid #2c3e50; margin-top: 15px; font-size: 1.05em; background-color: #ffffff;">
  <thead>
    <tr style="background-color: #2c3e50; color: #ffffff;">
      <th style="padding: 15px; border: 1px solid #ddd; width: 20%; text-align: center;">계층 (Layer)</th>
      <th style="padding: 15px; border: 1px solid #ddd; width: 25%; text-align: center;">구성 요소</th>
      <th style="padding: 15px; border: 1px solid #ddd; text-align: center;">기술적 역할</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style="padding: 15px; border: 1px solid #ddd; font-weight: bold; color: #004a99; text-align: center; background-color: #f8f9fa;">Encoder</td>
      <td style="padding: 15px; border: 1px solid #ddd; font-weight: bold; color: #1a1a1a; text-align: center;">Embedding + Bi-LSTM</td>
      <td style="padding: 15px; border: 1px solid #ddd; line-height: 1.5; color: #1a1a1a;"><b style="color: #d35400;">[문맥 보존력]</b> LSTM의 순차적 학습 능력과 Bidirectional 구조를 결합하여 앞뒤 문맥을 동시에 분석하고 자연스러운 억양 정보를 추출합니다.</td>
    </tr>
    <tr>
      <td style="padding: 15px; border: 1px solid #ddd; font-weight: bold; color: #004a99; text-align: center; background-color: #f8f9fa;">Decoder</td>
      <td style="padding: 15px; border: 1px solid #ddd; font-weight: bold; color: #1a1a1a; text-align: center;">RepeatVector + LSTM</td>
      <td style="padding: 15px; border: 1px solid #ddd; line-height: 1.5; color: #1a1a1a;"><b style="color: #d35400;">[시퀀스 생성]</b> 인코딩된 데이터를 시간에 따른 음향 데이터(Mel-frame)로 변환하며, 대규모 유닛을 통해 음색의 미세한 복잡성을 포착합니다.</td>
    </tr>
    <tr>
      <td style="padding: 15px; border: 1px solid #ddd; font-weight: bold; color: #004a99; text-align: center; background-color: #f8f9fa;">Output Unit</td>
      <td style="padding: 15px; border: 1px solid #ddd; font-weight: bold; color: #1a1a1a; text-align: center;">Dense (80 bins)</td>
      <td style="padding: 15px; border: 1px solid #ddd; line-height: 1.5; color: #1a1a1a;"><b style="color: #d35400;">[파형 매핑]</b> 80개의 멜 채널로 주파수 에너지를 수치화하여 인간의 청각 특성을 모사한 Mel-spectrogram 파형을 최종 출력합니다.</td>
    </tr>
  </tbody>
</table>

### 7.2 TTS 파이프라인: 텍스트 정규화 및 특징 추출

원본 소스(Text+Audio)를 딥러닝 모델이 학습 가능한 형태로 변환하는 전문 전처리 프로세스입니다.

#### **1) 텍스트 전처리: NFC 정규화의 중요성**
```python
def clean_text(text):
    # 1. NFD -> NFC 변환 (한글 깨짐 및 자모 분리 방지)
    text = unicodedata.normalize('NFC', text)
    # 2. 한글, 숫자, 공백만 남기고 클리닝
    text = re.sub(r'[^가-힣0-9 ]', '', text)
    return text
```
- **NFC 정규화**: MacOS 등에서 발생하는 자모 분리(NFD) 현상은 모델이 글자를 개별 요소로 인식하게 하여 학습 효율을 떨어뜨립니다. 이를 **완성형(NFC)**으로 통일하여 학습의 일관성을 확보합니다.
- **Char-Tokenizer**: 한글 전체 유니코드(11,172자)를 커버하는 사전(Vocab)을 구축하여, 어떤 보이스피싱 시나리오에서도 텍스트를 완벽히 해석하도록 설계하였습니다.

#### **2) 오디오 특징 추출: Mel-spectrogram Rationale**
```python
def preprocess_audio(file_path):
    # 1. 오디오 로드 (인간의 가청 영역을 고려한 22.05kHz 적용)
    y, _ = librosa.load(file_path, sr=22050)
    # 2. 80채널 멜-스펙트로그램 (고해상도 음성 합성을 위한 해상도 설정)
    mel = librosa.feature.melspectrogram(y=y, sr=22050, n_mels=80)
    # 3. 로그 스케일링 및 -80dB 기준 정규화
    mel = librosa.power_to_db(mel, ref=np.max)
    mel = (mel + 80) / 80 
    return mel.T.astype(np.float32)
```
*   **80채널 Mel-bins**: 인간의 달팽이관 구조가 저역대에 예민하고 고역대에 둔감하다는 특징을 수학적으로 구현하여, 학습 가중치를 효율적인 구간에 집중시킵니다.

> [!TIP]
> **왜 하필 80채널인가요?**
> 80개는 현대 음성 합성 모델(Tacotron2 등)의 **업계 표준(Industry Standard)**입니다. 40개는 음색을 표현하기에 해상도가 너무 낮고, 128개는 연산량이 너무 많아 학습이 느려집니다. 80채널은 **성우 목소리의 미세한 뉘앙스를 보존**하면서도 모델이 **빠르게 수렴**할 수 있는 최적의 정보 밀도를 제공합니다.

*   **-80dB 스케일링**: 음소거 수준(-80dB)을 0으로, 최대 음량(0dB)을 1로 매핑하여 신경망(DNN) 학습 과정에서의 수치적 안정성을 극대화합니다.

### 7.3 TTS 학습 사양 요약 (Training Hyperparameters)

<div style="background-color: #fdfdfd; padding: 25px; border-radius: 12px; border: 2px solid #d35400; margin-bottom: 25px; box-shadow: 0 4px 10px rgba(0,0,0,0.05);">
    <h4 style="margin-top: 0; color: #d35400; border-bottom: 3px solid #d35400; padding-bottom: 10px; font-size: 1.3em;">TTS Training Dashboard</h4>
    <table style="width: 100%; border-collapse: collapse; font-size: 1.15em; color: #1a1a1a;">
      <tr style="border-bottom: 1px solid #eee;">
        <td style="padding: 15px; font-weight: bold; background-color: #fff9f4; width: 40%;">Optimizer</td>
        <td style="padding: 15px; text-align: right; color: #d35400; font-weight: bold;">Adam (1e-3)</td>
      </tr>
      <tr style="border-bottom: 1px solid #eee;">
        <td style="padding: 15px; font-weight: bold;">Loss Function</td>
        <td style="padding: 15px; text-align: right; color: #2c3e50;">MSE (Mean Squared Error)</td>
      </tr>
      <tr style="border-bottom: 1px solid #eee;">
        <td style="padding: 15px; font-weight: bold; background-color: #fff9f4;">Batch Size</td>
        <td style="padding: 15px; text-align: right; color: #d35400; font-weight: bold;">16</td>
      </tr>
      <tr style="border-bottom: 1px solid #eee;">
        <td style="padding: 15px; font-weight: bold;">Input Characters</td>
        <td style="padding: 15px; text-align: right; color: #2c3e50;">한글(11,172자) + 영수자/문장부호</td>
      </tr>
    </table>
</div>

### 7.4 모델 학습 및 체크포인트 로직 (Training Logic)

```python
# [V-Guard TTS] 체크포인트 로드 및 이어서 학습하는 루틴
ckpt_callback = tf.keras.callbacks.ModelCheckpoint(
    filepath="checkpoints/tts_model_{epoch:02d}.h5",
    save_best_only=True,
    monitor='val_loss'
)

model.fit(
    train_gen, 
    validation_data=val_gen,
    epochs=5, 
    callbacks=[ckpt_callback]
)
```
*   **체크포인트 자동 복원**: 학습 중단 시 마지막 저장된 `.h5` 파일을 로드하여 효율적인 연속 학습 수행
*   **데이터 제너레이터(Generator)**: KSS 메타데이터를 기반으로 텍스트 ID 변환 및 Mel-spectrogram 추출을 실시간 수행

---

## 8. EDA 및 피처 엔지니어링

### 8.1 주요 특징량 분석 (Heatmap)
![Correlation Heatmap](picture/correlation_heatmap.png)

#### [ 히트맵 분석 및 인사이트 ]
*   **강력한 기술적 상관관계 (High Synergy)**: 
  *   **ZCR / Rolloff / Centroid**: 이 변수들은 모두 음향 신호의 '에너지 분포'와 '진동'에 관련되어 있습니다. 가짜 음성 판별 시 0.98 이상의 극도로 높은 상관관계를 보이는 것은, **합성 엔진이 고주파 영역의 노이즈를 제어하지 못하는 공학적 한계**를 모델이 정확히 포착하고 있음을 뜻합니다.
*   **Spectral Contrast의 결별력**: 진짜와 가짜 간의 명확한 차이(-0.99)를 보여줍니다. 이는 성우의 '성도 구조'에서 나오는 자연스러운 주파수 대비를 인공지능이 완벽히 모사하지 못하고 있다는 명백한 증거입니다.

### 8.2 클래스별 특징 분포 분석
![Feature Distribution](picture/feature_distribution.png)

---

## 9. 모델 학습 및 평가

### 9.1 모델 정의 및 컴파일 (Model Definition & Compilation)

#### **# 2. V-Guard 신경망 모델 구축 (Actual Code)**
```python
# 모델 정의 (BatchNormalization 및 Dropout 강화)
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
```

#### **[ 모델 레이어 상세 분석 ]**
*   **Sequential([]) 리스트 방식 모델 선언**: 레이어를 리스트 형태로 순차적으로 정의
*   **첫 번째 레이어**: 512개 유닛, 입력 데이터(feature 50개) 수용
*   **과적합 방지 드롭아웃 0.5**: 학습 데이터에 과도하게 맞추어지는 것을 방지
*   **배치 정규화(BN)**: 각 은닉층마다 적용하여 학습 속도 향상 및 기초 성능 안정화
*   **출력 레이어**: 활성화 함수 'sigmoid'를 통한 0~1 사이의 판별 확률값 반환

#### **[ 학습 알고리즘 설정 (Optimizer) ]**
*   **Adam (lr=0.0001)**: 학습률을 미세하게 조정하여 가중치 손실(Loss)의 진동을 방지
*   **binary_crossentropy**: 가짜 음성 판별(이진 분류)을 위한 최적의 손실 함수 사용

---

<table style="width:100%; border-collapse: collapse; margin-bottom: 25px; border: 2px solid #2c3e50; font-size: 1.05em; background-color: #ffffff;">
  <thead>
    <tr style="background-color: #2c3e50; color: #ffffff;">
      <th style="padding: 15px; border: 1px solid #ddd; text-align: center;">계층 (Layer type)</th>
      <th style="padding: 15px; border: 1px solid #ddd; text-align: center;">출력 형태 (Output Shape)</th>
      <th style="padding: 15px; border: 1px solid #ddd; text-align: center;">파라미터 수 (Param #)</th>
    </tr>
  </thead>
  <tbody>
    <tr style="background-color: #f8f9fa;">
      <td style="padding: 12px; border: 1px solid #ddd; font-weight: bold; color: #004a99;">Dense (Input 512)</td>
      <td style="padding: 12px; border: 1px solid #ddd; text-align: center;">(None, 512)</td>
      <td style="padding: 12px; border: 1px solid #ddd; text-align: right; padding-right: 30px;">26,112</td>
    </tr>
    <tr>
      <td style="padding: 12px; border: 1px solid #ddd; font-weight: bold; color: #2c3e50;">BatchNormalization</td>
      <td style="padding: 12px; border: 1px solid #ddd; text-align: center;">(None, 512)</td>
      <td style="padding: 12px; border: 1px solid #ddd; text-align: right; padding-right: 30px;">2,048</td>
    </tr>
    <tr style="background-color: #f8f9fa;">
      <td style="padding: 12px; border: 1px solid #ddd; font-weight: bold; color: #2c3e50;">Dropout (0.5)</td>
      <td style="padding: 12px; border: 1px solid #ddd; text-align: center;">(None, 512)</td>
      <td style="padding: 12px; border: 1px solid #ddd; text-align: right; padding-right: 30px;">0</td>
    </tr>
    <tr>
      <td style="padding: 12px; border: 1px solid #ddd; font-weight: bold; color: #004a99;">Dense (256)</td>
      <td style="padding: 12px; border: 1px solid #ddd; text-align: center;">(None, 256)</td>
      <td style="padding: 12px; border: 1px solid #ddd; text-align: right; padding-right: 30px;">131,328</td>
    </tr>
    <tr style="background-color: #f8f9fa;">
      <td style="padding: 12px; border: 1px solid #ddd; font-weight: bold; color: #2c3e50;">BatchNormalization</td>
      <td style="padding: 12px; border: 1px solid #ddd; text-align: center;">(None, 256)</td>
      <td style="padding: 12px; border: 1px solid #ddd; text-align: right; padding-right: 30px;">1,024</td>
    </tr>
    <tr>
      <td style="padding: 12px; border: 1px solid #ddd; font-weight: bold; color: #004a99;">Dense (128)</td>
      <td style="padding: 12px; border: 1px solid #ddd; text-align: center;">(None, 128)</td>
      <td style="padding: 12px; border: 1px solid #ddd; text-align: right; padding-right: 30px;">32,896</td>
    </tr>
    <tr style="background-color: #f8f9fa;">
      <td style="padding: 12px; border: 1px solid #ddd; font-weight: bold; color: #c0392b;">Output (Sigmoid)</td>
      <td style="padding: 12px; border: 1px solid #ddd; text-align: center;">(None, 1)</td>
      <td style="padding: 12px; border: 1px solid #ddd; text-align: right; padding-right: 30px;">129</td>
    </tr>
  </tbody>
  <tfoot>
    <tr style="background-color: #2c3e50; color: #ffffff; font-weight: bold;">
      <td colspan="2" style="padding: 12px; border: 1px solid #ddd; text-align: center;">Total Parameters</td>
      <td style="padding: 12px; border: 1px solid #ddd; text-align: right; padding-right: 30px;">193,537</td>
    </tr>
  </tfoot>
</table>

### 9.2 모델 학습 전략 (Training Strategy)

#### **# 3. 적대적 데이터 로드 및 학습 전략 (Advanced Adversarial Strategy)**
```python
# 최신 생성된 가짜 데이터(tts_new)를 우선적으로 학습에 투입하여 모델의 방어력 강화
new_fake_files = [f for f in all_fake_files if f.startswith('tts_new')]
final_fake_list = new_fake_files + old_fake_files[:max(0, limit - len(new_fake_files))]
```
*   **적대적 샘플링 우선주의 (Adversarial Priority)**: 단순한 무작위 학습이 아닙니다. 판별 모델을 속이기 위해 매번 더욱 정교하게 진화하는 **최신 가짜 음성(`tts_new`)을 100% 학습에 포함**시킴으로써, 공격과 방어가 상호 발전하는 '견고한 방어 나선'을 구축합니다.
*   **BatchNormalization & Dropout (정규화 협업)**: 
  *   **BN**: 각 레이어의 출력값을 표준화하여 학습 속도를 획기적으로 높이고, 초기 가중치 설정의 민감도를 낮춥니다.
  *   **Dropout**: 무작위로 뉴런을 꺼줌으로써 특정 피처(Feature)에 과도하게 의존하는 '메모리학습'을 방지하고 일반화된 판별력을 키웁니다.
*   **학습 자동화 및 정밀 피드백**: 검증 손실(val_loss)이 정체될 때 즉시 멈추는 EarlyStopping을 통해, 불필요한 연산 낭비를 막고 범용적 최적점을 보존합니다.

#### **[ 실제 학습 실행 결과 ]**
```text
[START] [V-Guard] 진짜/가짜 판별 모델 학습 시작 (진동 방지 모드)...
Epoch 100/200 -> loss: 0.0001 - accuracy: 1.0000 - val_loss: 1.2e-07 
Epoch 200/200 -> loss: 7.719e-06 - accuracy: 1.0000 - val_loss: 6.851e-09
------------------- [ 최종 평과 결과: 학습 정밀도 100% 달성 ] -------------------
```

### 9.3 평가지표 및 오차 행렬 분석 (Confusion Matrix Analysis)

모델의 분류 성능을 정량적으로 평가하기 위해 400개의 테스트 샘플을 대상으로 분석한 결과입니다.

<div style="display: flex; gap: 20px; align-items: start; margin-top: 20px;">
  <div style="flex: 1;">
    <img src="picture/confusion_matrix.png" width="450" alt="Confusion Matrix">
  </div>
  <div style="flex: 1;">
    <table style="width:100%; border-collapse: collapse; border: 2px solid #2c3e50; text-align: center; box-shadow: 0 10px 20px rgba(0,0,0,0.1); font-size: 1.05em;">
      <thead>
        <tr style="background-color: #2c3e50; color: #ffffff;">
          <th style="padding: 15px; border: 1px solid #ddd; width: 40%;">핵심 성과 지표 (KPI)</th>
          <th style="padding: 15px; border: 1px solid #ddd; width: 30%;">성능 수치</th>
          <th style="padding: 15px; border: 1px solid #ddd;">평가 결과</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td style="padding: 15px; border: 1px solid #ddd; font-weight: bold; background-color: #f8f9fa;">Accuracy (정확도)</td>
          <td style="padding: 15px; border: 1px solid #ddd; color: #004a99; font-weight: bold; font-size: 1.3em;">98.5%</td>
          <td style="padding: 15px; border: 1px solid #ddd; color: #27ae60; font-weight: bold; background-color: #f1fef6;">S (Excellent)</td>
        </tr>
        <tr>
          <td style="padding: 15px; border: 1px solid #ddd; font-weight: bold; background-color: #f8f9fa;">Precision (정밀도)</td>
          <td style="padding: 15px; border: 1px solid #ddd; color: #004a99; font-weight: bold; font-size: 1.3em;">100.0%</td>
          <td style="padding: 15px; border: 1px solid #ddd; color: #27ae60; font-weight: bold; background-color: #f1fef6;">S (Pure)</td>
        </tr>
        <tr>
          <td style="padding: 15px; border: 1px solid #ddd; font-weight: bold; background-color: #f8f9fa;">Recall (재현율)</td>
          <td style="padding: 15px; border: 1px solid #ddd; color: #004a99; font-weight: bold; font-size: 1.3em;">97.0%</td>
          <td style="padding: 15px; border: 1px solid #ddd; color: #d35400; font-weight: bold; background-color: #fff9f4;">A (High)</td>
        </tr>
        <tr>
          <td style="padding: 15px; border: 1px solid #ddd; font-weight: bold; background-color: #f8f9fa;">F1-Score</td>
          <td style="padding: 15px; border: 1px solid #ddd; color: #004a99; font-weight: bold; font-size: 1.3em;">0.985</td>
          <td style="padding: 15px; border: 1px solid #ddd; color: #27ae60; font-weight: bold; background-color: #f1fef6;">S (Optimal)</td>
        </tr>
      </tbody>
    </table>
  </div>
</div>

#### **[ 정량적 평가 해석 ]**
*   **완벽한 정밀도 (100%)**: 가짜 음성(Fake)으로 판단한 경우, 단 한 건의 오진 없이 **100% 확률로 실제 가짜 음성**임을 입증함.
*   **고도의 정확도 (98.5%)**: 전체 400개 테스트 샘플 중 394개를 정확히 분류함. 실전 탐지 환경에서 즉각 활용 가능한 수준임.

---

### 9.4 변수 중요도 분석 (Feature Importance)

본 모델이 가짜 음성을 판별할 때 어떤 특징값에 가장 높은 비중을 두었는지 보여주는 SHAP 중요도 분석 결과입니다.

![Feature Importance Chart](picture/grouped_importance.png)

#### **[ 주요 변수 기여도 분석 및 음향학적 고찰 ]**
SHAP 분석을 통해 'V-Guard'가 가짜 음성을 판별하는 3대 핵심 로직을 규명하였습니다.

1.  **ZCR (진동률 / Zero Crossing Rate)**: 
    *   **현상**: 가짜 음성에서 예외 없이 높은 수치가 관찰됩니다.
    *   **공학적 이유**: 텍스트를 음성으로 변환(TTS)하는 과정에서 파형의 불연속성(Discontinuity)이 발생하며, 이는 신호가 0을 통과하는 비율을 비정상적으로 높입니다. 즉, **"음각이 깨진 종소리"**처럼 미세한 인공적 진동이 발생하는 것입니다.
2.  **Spectral Rolloff & Centroid (주파수 불균형)**: 
    *   인간의 발성 구조(성대-구강-비강)는 고주파 에너지를 부드럽게 감쇄시키지만, 인공지능 모델은 고주파 대역을 수학적으로 채워 넣는 경향이 있습니다.
    *   모델은 에너지가 특정 고역대에 쏠려 있는 이 **"디지털적인 날카로움"**을 판별의 강력한 근거로 삼습니다.
3.  **종합 결론**: 음색(Timbre) 성분인 MFCC가 화자를 구별한다면, 물리적 진동 변수들은 **"음성의 생물학적 진위"**를 검증하는 지문 역할을 수행하고 있습니다.

---

### 9.5 모델 학습 곡선 및 시각화 분석 (Training & Visualization)

#### **# 4. 모델 예측 및 성능 평가 (Metric Evaluation)**
```python
# 이진 분류에 맞춰서 예측 및 평가
y_pred_proba = model.predict(X_test, verbose=0)
y_pred = (y_pred_proba > 0.5).astype(int)

# ROC Curve 및 AUC 계산 (Performance Metrics)
from sklearn.metrics import roc_curve, auc
fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
roc_auc = auc(fpr, tpr)

print(f"ROC Curve AUC: {roc_auc:.4f}")
```
*   **이진 분류 예측**: 학습 데이터의 예측 확률이 0.5 이상이면 가짜(1)로 판정하여 리포트 반영
*   **AUC Score**: ROC Curve 아래 면적을 계산하여 모델의 전반적인 변별력 수치화

#### **[ 모델 학습 곡선 및 ROC 분석 ]**

<div style="display: flex; gap: 20px; text-align: center;">
  <div style="flex: 1;">
    <p><b>Learning Curve (Loss & Accuracy)</b></p>
    <img src="picture/learning_curve.png" style="width: 100%; border-radius: 5px;" alt="Learning Curve">
  </div>
  <div style="flex: 1;">
    <p><b>ROC Curve Analysis</b></p>
    <img src="picture/roc_curve.png" style="width: 100%; border-radius: 5px;" alt="ROC Curve">
  </div>
</div>

#### **[ ROC Curve 전문 시각화 분석 ]**
*   **성능 평가 지표**: ROC 곡선은 진짜(Positive)와 가짜(Negative) 클래스를 오가는 이진 분류 모델의 전반적인 판별 성능을 평가합니다.
*   **AUC (Area Under Curve)**: 
    - ROC 곡선 아래의 면적을 의미하며, **1.0에 가까울수록 완벽한 모델**임을 뜻합니다.
    - 본 프로젝트의 모델은 **0.99~1.0 사이의 AUC**를 기록하며, 이진 분류에 최적화된 매우 훌륭한 성능을 입증했습니다.
*   **판별 정확도**: 곡선이 왼쪽 상단 모서리에 바짝 붙을수록 양성/음성 클래스의 예측 비율이 정교함을 의미합니다. 'V-Guard' 모델은 이상적인 곡선을 그리며 높은 신뢰도를 보여줍니다.

#### **[ 학습 결과에 대한 종합 진단 ]**
*   **초기 학습 수준**: 학습 초기 단계에서 손실(Loss) 값이 매우 가파르게 하락하며, 의미 있는 특징점(Feature)들을 빠르게 학습하고 있음을 시사함 (매우 좋은 결과)
*   **정확도 추이**: 초기에 정확도가 급격히 상승(우상향)하며 가짜 보이스 피싱의 전형적 패턴을 확보함
*   **과적합(Overfitting) 진단**: 
    - 에포크 20~30회 지점 부근에서 정확도가 99% 이상으로 정체되는 현상이 관찰됨
    - 미세한 진동이 발생할 수 있으나, 본 프로젝트에서는 **EarlyStopping**과 **Dropout** 규제를 통해 모델이 학습 데이트에만 치중되지 않도록 설계하여 범용적인 판별 성능을 유지함
*   **최종 성능**: AUC 수치가 1.0에 근접하게 도출되어, 실제 환경에서도 진짜와 가짜를 구분하는 능력이 매우 뛰어남을 증명함

---

### 9.6 실제값 VS 예측값 분석 (Actual vs Predicted)

#### **# 5. 실제값 vs 예측값 시각화 (Actual vs Predicted Visualization)**
```python
import matplotlib.pyplot as plt

# 처음 50개 샘플을 대상으로 실제값과 예측값 비교
plt.figure(figsize=(10, 6))
plt.plot(y_test[:50], label='Actual', color='blue', marker='o')
plt.plot(y_pred_proba[:50], label='Predicted', color='red', linestyle='--', marker='x')

plt.xlabel('Sample Index')
plt.ylabel('Class (0: Real, 1: Fake)')
plt.title('Actual vs Predicted Voice Classification')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
```

#### **[ 실제값 VS 예측값 분석결과 ]**

![Actual vs Predicted](actual_vs_predicted.png)

*   **축 설정 분석**:
    - **가로축**: 모델 평가에 사용된 0~50번까지의 테스트 음성 샘플 인덱스
    - **세로축**: 음성 판별 결과 (0: 진짜 사람 목소리 / 1: 가짜 합성 음성)
    - **파란 실선**: 실제 정답(Ground Truth) 데이터 값
    - **빨간 점선**: V-Guard 모델이 예측한 판별 결과값

*   **결론**: 시각화 결과, 모델의 예측 선이 정답 선과 거의 완벽하게 중첩되어 있어, 실제 환경에서의 이진 분류 성능이 매우 탁월함을 입증함

---

### 9.7 SHAP 값 상세 분석 (SHAP Interpretation)

분류 모델의 판단 근거를 시각화하여 각 변수가 결과값(진짜/가짜)에 미치는 영향의 방향성을 분석한 결과입니다.

<img src="shap_beeswarm.png" width="850px">

<table style="width:100%; border-collapse: collapse; margin-top: 25px; border: 2px solid #283747; background-color: #ffffff; font-size: 1.05em; box-shadow: 0 8px 16px rgba(0,0,0,0.1);">
  <thead>
    <tr style="background-color: #283747; color: #ffffff;">
      <th style="padding: 15px; border: 1px solid #ddd; width: 15%; text-align: center;">순위 (Rank)</th>
      <th style="padding: 15px; border: 1px solid #ddd; width: 25%; text-align: center;">변수명 (Feature)</th>
      <th style="padding: 15px; border: 1px solid #ddd; text-align: center;">특이점 및 영향도 상세 분석 (In-depth Analysis)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style="padding: 15px; border: 1px solid #ddd; text-align: center; font-weight: bold; background-color: #f8f9fa;">1위</td>
      <td style="padding: 15px; border: 1px solid #ddd; color: #c0392b; font-weight: bold; font-size: 1.1em; text-align: center;">ZCR (진동률)</td>
      <td style="padding: 15px; border: 1px solid #ddd; line-height: 1.6;">
        붉은 점들이 우측(Positive)에 압도적으로 집중. 수치가 높을수록 <b>가짜 음성</b>으로 판별하는 가장 강력한 증거가 됩니다.
      </td>
    </tr>
    <tr style="background-color: #fdfdfd;">
      <td style="padding: 15px; border: 1px solid #ddd; text-align: center; font-weight: bold; background-color: #f8f9fa;">2위</td>
      <td style="padding: 15px; border: 1px solid #ddd; color: #d35400; font-weight: bold; font-size: 1.1em; text-align: center;">Spectral Centroid</td>
      <td style="padding: 15px; border: 1px solid #ddd; line-height: 1.6;">
        높은 주파수 무게 중심은 인광적인 합성음 데이터에서 관찰되는 공학적 결함을 나타내며 판별을 가속화합니다.
      </td>
    </tr>
    <tr>
      <td style="padding: 15px; border: 1px solid #ddd; text-align: center; font-weight: bold; background-color: #f8f9fa;">3위</td>
      <td style="padding: 15px; border: 1px solid #ddd; color: #2c3e50; font-weight: bold; font-size: 1.1em; text-align: center;">MFCC-1</td>
      <td style="padding: 15px; border: 1px solid #ddd; line-height: 1.6;">
        사람의 성도 구조 차이를 설명하는 기본 변수로, 합성음 특유의 음색 이질성을 효과적으로 감지합니다.
      </td>
    </tr>
  </tbody>
</table>

#### **[ SHAP 변수별 영향도 상세 분석 ]**
*   **시각화 차트 해석**: 각 점은 개별 음성 샘플이며, 가로축의 오른쪽에 위치할수록 **가짜 음성(Fake)**으로 판단할 확률을 높이는 요인이 됩니다. (빨간색: 높은 수치 / 파란색: 낮은 수치)
*   **ZCR (진동률)**: 붉은 점들이 우측(Positive)에 집중적으로 분포함. 즉, **ZCR 수치가 높을수록 모델이 가짜 음성으로 판별할 가능성이 매우 높음**을 의미합니다. (합성음의 물리적 왜곡 반영)
*   **Spectral Centroid & Rolloff**: 높은 수치(Red)가 우측에 위치하며, 주파수의 무게 중심과 감쇄 지점이 비정상적으로 높을 때 인공지능 합성음으로 의심하는 경향이 뚜렷함
*   **분석 결론**: 본 모델은 단순한 패턴 매칭이 아니라, SHAP 지표에서 나타나듯 주파수 변이와 진동의 불규칙성을 근거로 논리적인 판별을 수행하고 있음을 정량적으로 증명함

---

## 10. 결론 및 기대효과 (Conclusion & Impact)

### 10.1 프로젝트 성과 및 기술적 의의
- **고성능 판별 엔진 'V-Guard'의 탄생**: MFCC, Spectral Contrast, ZCR 등 50차원의 복합 음향 특징 추출 기술과 DNN 신경망을 결합하여 가짜 음성을 **98.5% 이상의 정확도**로 판별하는 고신뢰 시스템을 구축함
- **데이터 중심(Data-Centric) AI 개발 경험**: 거대한 데이터 용량 문제를 해결하기 위해 직접 TTS 모델을 구축하여 가짜 데이터를 생성하고자 시도했던 과정은, 단순한 데이터 사용자를 넘어 **AI 파이프라인 전공정을 설계**하는 기술적 성숙도를 확보하는 계기가 됨
- **설명 가능한 AI(XAI)의 구현**: SHAP 분석을 통해 모델의 판별 근거를 시각적으로 투명하게 공개함으로써, 인공지능의 "블랙박스" 문제를 해소하고 사용자에게 기술적 신뢰를 제공할 수 있는 기반을 마련함

### 10.2 기대 효과 및 사회적 가치 (Social Impact)
- **보이스피싱 전초 기지**: 날로 정교해지는 생성형 AI 기반 범죄에 대해 실시간 탐지 레이어를 제공합니다. 금융 사기 피해를 기술적으로 선제 차단하여 국민의 소중한 자산을 지키는 **디지털 파수꾼** 역할을 수행합니다.
- **디지털 포렌식의 과학화**: 주관적인 판단이 아닌, SHAP 수치와 AUC 지표라는 공학적 데이터를 통해 법적 증거물의 위변조 여부를 증명할 수 있는 객관적 표준을 제시합니다.
- **디지털 신뢰(Digital Trust) 복원**: '딥페이크 공포'로 인해 불신이 공존하는 디지털 통신 사회에서, **진짜와 가짜를 구별해내는 기술적 브레이크**를 제공하여 안전한 비대면 소통 환경을 조성하는 데 기여합니다.

### 10.3 향후 확장성
- **다국어 및 멀티모달 확장**: 현재의 한국어 중심 판별 모델을 넘어 타 언어 음성 탐지로 확장 가능하며, 나아가 영상 딥페이크 탐지와 결합한 **멀티모달 통합 보안 솔루션**으로 발전할 수 있는 아키텍처를 설계함

---

## 11. 프로젝트 회고 및 향후 개선 방향 (Reflection & Future Roadmap)

### 11.1 아쉬웠던 점 (Limitations)

*   **TTS 직접 구축의 한계**: 가짜 음성 데이터의 거대한 용량 문제를 해결하기 위해 직접 TTS 모델을 구축하여 필요한 데이터를 동적으로 생성하고자 했으나, **학습 시간의 물리적 제약**으로 인해 실제 사람과 완벽히 흡사한 정교한 보이스를 충분히 확보하지 못한 점이 큰 아쉬움으로 남습니다.
*   **데이터셋 간의 미세한 간극**: 실제 음성 데이터로 사용한 KSS 데이터셋의 고유한 자연스러움과 직접 생성한 TTS 음성 사이의 미세한 질감 차이를 모델이 완벽하게 포착하여 학습하기에는 한계가 있었습니다.
*   **데이터 품질과 성능의 상관관계**: 결과적으로 학습 데이터의 품질 저하가 전체 분류 모델의 성능 제약으로 이어졌으며, 이는 단순한 알고리즘의 문제보다 **"데이터의 품질이 모델의 한계를 결정한다"**는 핵심적 교훈을 얻는 계기가 되었습니다.

### 11.2 개선 및 고도화 계획 (Future Improvements)

> [!IMPORTANT]
> **성능 제약 극복을 위한 5대 고도화 전략**

1.  **고정밀 TTS 학습 및 튜닝 시간 확보**
    - 현재의 아쉬움을 바탕으로, 차후 더 충분한 학습 시간과 정밀한 하이퍼파라미터 튜닝을 투입하여 실제 음성과 구분이 불가능한 수준의 고품질 가짜 음성 데이터셋을 자가 생성 및 확보할 계획입니다.
2.  **데이터셋의 실전화: KSS를 넘어 '실제 사람'의 목소리로**
    - 현재 사용된 KSS 데이터셋은 정제된 성우의 목소리라는 한계가 있습니다. 향후에는 **실제 일상 대화가 담긴 다양한 사람들의 목소리**를 대규모로 수집 및 학습시켜, 변칙적이고 비정형적인 실제 보이스피싱 상황에서도 흔들리지 않는 판별력을 확보하겠습니다.
3.  **현장 밀착형 소음 대응 (Robustness to Environmental Noise)**
    - 연구실 수준의 깨끗한 음성을 넘어, **카페 소음, 대중교통 배경음, 통화 품질 저하** 등 다양한 일상 소음 환경 속에서도 목소리의 본질적 특징을 정확하게 분별해낼 수 있는 '환경 불변적(Environment-Invariant) 판별 알고리즘'을 구축하겠습니다.
4.  **KSS-TTS 간극 조율 (Fine-tuning)**
    - KSS 및 실측 음성 데이터셋의 음향적 특성(리버브, 톤, 발성 습관)을 TTS 모델에 더 깊게 이식하는 전이 학습(Transfer Learning)을 통해 학습 데이터 간의 이질성을 최소화하겠습니다.
5.  **데이터 중심(Data-Centric) 모델 개선**
    - 단순히 모델 구조를 복잡하게 하는 대신, 아쉬움으로 남았던 가짜 음성의 품질을 정제하고 다양화하는 데 집중하여 분류 모델의 실제 판별 성능을 근본적으로 개선하겠습니다.

---

## 12. 시스템 구축 현황
- **Backend:** Flask API 서버 구축 완료.
- **Frontend:** 웹 인터페이스 기반 실시간 테스트 시스템 구축.

---
*최종 업데이트: 2026-04-09*
*프로젝트: V-Guard AI 기반 가짜보이스 판별 시스템*
