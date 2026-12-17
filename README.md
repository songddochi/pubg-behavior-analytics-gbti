# Large-Scale Telemetry Ingestion & Behavioral Segmentation Pipeline

> **API Data Ingestion (170K+ Matches) · DBSCAN + RBF-SVM · Mann-Whitney U Validation · Behavioral Analytics**  
> **ToBig's 22nd Conference Project**

---

## 1. Overview

단순 스코어·킬/데스 지표를 넘어, **17만 건의 매치 텔레메트리와 96명 유저의 50개 행동 변수**를 API로 수집·정제하여 비매너 여부 및 플레이 성향을 정량화하고, **32개 행동 세그먼트(16 대분류) 기반 유저 성향 분류 엔진(G-BTI) 프로토타입**을 구현했습니다.

---

## 2. Pipeline Architecture

```mermaid
flowchart LR
    A[PUBG Open API<br/>170,000+ Matches · 50 Features] --> B[Preprocessing &<br/>Non-linear Feature Scaling]
    B --> C[DBSCAN Clustering<br/>Normal 1,420 vs Toxic 27]
    C --> D[RBF-SVM Classifier<br/>Dynamic Threshold Tuning]
    D --> E[Mann-Whitney U Test<br/>팀킬 비율 등 통계적 유의성 검증]
    E --> F[G-BTI Persona Engine<br/>32 Personas & Movement Visualization]
```

---

## 3. Engineering & Statistical Highlights

- **API Ingestion Pipeline**: 17만 건 규모의 매치 데이터를 API 기반으로 수집·정제하여 유저별 50개 행동 파생변수 테이블 구축
- **Two-Stage Anomaly & Behavior Modeling**:
  1. 비선형 행동 데이터 분포를 반영하기 위해 **DBSCAN**으로 매너(`1,420건`)와 비매너(`27건`) 군집 라벨링
  2. **RBF 커널 SVM** 및 동적 임계값(Dynamic Threshold) 최적화로 분류 성능 고도화
- **Statistical Validation**: 팀킬 비율 등 핵심 행동 지표에 대해 비모수 검정(**Mann-Whitney U Test**)을 수행하여 군집 간 차이의 통계적 정당성 확보
- **Productization**: 16가지 대분류(32개 세부 페르소나) 성향 지표와 플레이어 이동 경로 시각화를 결합한 서비스 프로토타입 구현

---

## 4. Tech Stack
`Python` · `PUBG Open API` · `pandas` · `scikit-learn (DBSCAN, RBF-SVM)` · `SciPy (Mann-Whitney U)`
