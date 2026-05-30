# 피부 질환 분류 모델

DINOv2 피처 추출과 머신러닝 분류기를 결합하여 6종의 피부 질환을 이미지 기반으로 분류하는 프로젝트입니다.

## 프로젝트 개요

외관상 유사하여 오진 가능성이 있는 6종 피부 질환을 자동 분류합니다. 사전 학습된 DINOv2로 이미지 특징을 추출하고, SVM·XGBoost·Logistic Regression으로 분류한 뒤 성능을 비교합니다.

## 분류 대상 질환

| 클래스 | 질환명 |
|---|---|
| Acne | 여드름 |
| Rosacea | 주사피부염 |
| Atopic Dermatitis | 아토피 피부염 |
| Bacterial Infection | 세균성 감염 |
| Contact Dermatitis | 접촉성 피부염 |
| Urticaria | 두드러기 |

## 실행 환경

- **권장**: Google Colab (GPU 런타임, Tesla T4 기준)
- Python 3.10+

## 파일 구성

```
├── Machine_Learning_Term_Project_colab.ipynb   # 메인 노트북
├── requirements.txt
└── README.md
```

## 환경 설정

```bash
pip install -r requirements.txt
```

Colab을 사용하는 경우 대부분의 패키지가 사전 설치되어 있으며, kaggle만 추가로 설치됩니다.

## 데이터셋 준비

본 프로젝트는 Kaggle의 DermNet 데이터셋을 사용합니다.
(License: CC BY-NC-ND 4.0, 비상업적·학술적 용도)

데이터셋은 노트북 실행 시 Kaggle API를 통해 자동으로 다운로드됩니다. 별도로 직접 받을 필요는 없으며, Kaggle API 키만 발급받으면 됩니다.

### Kaggle API 키 발급

1. Kaggle 로그인 → 우측 상단 프로필 → Settings
2. API 항목에서 "Create New Token" 클릭
3. 발급된 username과 key를 노트북 셀에 입력

## 재현 방법

아래 순서대로 진행하면 동일한 결과를 재현할 수 있습니다.

### 1. 노트북 열기 및 GPU 설정
- Colab에 `Machine_Learning_Term_Project_colab.ipynb` 업로드
- 런타임 → 런타임 유형 변경 → 하드웨어 가속기: T4 GPU 선택

### 2. Kaggle API 키 입력
노트북의 Kaggle 설정 셀에서 본인의 정보를 입력합니다.
```python
KAGGLE_USERNAME = "본인_캐글_사용자명"
KAGGLE_KEY      = "본인_API_키"
```

### 3. 셀 순서대로 실행
노트북의 셀을 위에서 아래로 순서대로 실행합니다.

| 단계 | 내용 |
|---|---|
| 환경 설정 | 한글 폰트 설치, GPU 확인 |
| 데이터 다운로드 | Kaggle API로 DermNet 자동 다운로드 |
| 클래스 구성 | 6종 선별, Acne/Rosacea 분리 |
| 피처 추출 | DINOv2-Base로 768차원 임베딩 추출 |
| 시각화 | PCA, t-SNE로 피처 공간 확인 |
| 모델 학습 | LR / XGBoost / SVM 학습 및 튜닝 |
| 성능 평가 | 평가지표 비교, Confusion Matrix |
| 추론 | 업로드한 이미지에 대한 예측 |

### 4. 피처 캐싱
추출된 DINOv2 피처는 Google Drive에 저장되어, 재실행 시 자동으로 로드됩니다. 최초 1회만 추출되므로 반복 실험이 빠릅니다.

## 주요 결과

| 모델 | Macro F1 | Macro Recall | ROC-AUC |
|---|---|---|---|
| Logistic Regression (기준) | 0.8074 | 0.8025 | 0.9532 |
| XGBoost (튜닝) | 0.7955 | 0.7861 | 0.9687 |
| **SVM (튜닝)** | **0.8484** | **0.8406** | **0.9810** |

최고 성능 모델은 SVM이며, 정확도(Macro F1) 84.8%를 달성했습니다.

## AI 활용 고지

본 프로젝트의 Python 소스 코드 작성에 Claude Code(Anthropic)를 사용했고, 
필요 파일 초안 작성, 실험 결과 이미지 생성, 의학정보 탐색 및 레퍼런스 탐색, 프레젠테이션 슬라이드 초안 작성에 Claude(Anthropic), ChatGPT(OpenAI)를 활용하였습니다.
