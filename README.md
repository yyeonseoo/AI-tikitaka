# ReactPilot: HTE 반응 조건 추천

팔라듐 촉매 짝지음 반응에서 **실험하기 전에 어떤 조건(리간드·염기·용매)부터 해 볼지 추천**하는 머신러닝 연구입니다. 이전에 쌓인 고속 대량 실험(HTE) 데이터로 학습한 모델이 새 출발물질의 수율을 예측하고, 예측이 높은 조건부터 4개씩 실험하도록 순서를 정합니다. 2026 AI 티키타카 전시 출품작(장려상)입니다.

## 핵심 결과

데이터: Buchwald–Hartwig (BH, 3,955건)와 Suzuki–Miyaura (SM, 5,760건 = 기질 쌍 15 × 조건 384). 평가는 시험할 기질을 학습에서 통째로 빼고 했고, 구간은 부트스트랩 95% 구간입니다. "준최적 조건"은 그 기질의 최고 수율에서 5%p 이내인 조건입니다.

| 질문 | 결과 |
|---|---|
| 처음 보는 출발물질의 수율을 맞히나 (BH) | 평균 오차 11.8%p (능형 회귀 15.8) |
| 실험 없이 바로 추천하면 (BH 제로샷) | 준최적 조건까지 1.3회 (무작위 3.9회) |
| 실험 없이 상위 20개를 추천하면 (SM) | 준최적 조건 포함 87% (무작위 38, 경험 기반 순서 60, 선형 80) |
| 4개씩 실험하며 찾으면 (SM, 최대 40회) | **11.1회** — 과거 데이터 없이 시작하는 표준 BO(GP + UCB) 21.1회보다 47% 적음 (−9.9 [−14.3, −5.5]) |
| 첫 배치를 모델 추천으로 시작하면 | 무작위 4개로 시작(13.7회)보다 2.6회 적음 (−2.6 [−3.6, −1.4]) |
| 과거 데이터가 늘면 | 과거 기질 쌍 1개 → 14개에서 59회 → 30회 (무작위 기댓값 79회) |

- 이득의 원천은 **축적된 과거 데이터를 다시 쓰는 것**입니다. 같은 과거 데이터를 넣은 GP(15.4회)와 LightGBM(13.7회)은 차이가 없습니다.
- 한계: 같은 데이터셋 안의 처음 보는 기질까지 검증했습니다. 처음 보는 리간드·작용기에서는 단순 방법보다 낫지 않았고, 다른 데이터셋과 실제 실험실 검증은 하지 않았습니다.

## 폴더

| 경로 | 내용 |
|---|---|
| [reaction/README.md](reaction/README.md) | 연구 전체: 단계별 계획(실행 전 확정)과 결과, 파일 설명 |
| [reaction/report/](reaction/report/) | 최종 보고서 (PDF, Word) |
| [reaction/dashboard/](reaction/dashboard/index.html) | 2D 대시보드: 추천 배치, 384개 조건 예측 지도, 탐색 곡선, 검증 |
| [reaction/demo2/](reaction/demo2/index.html) | 전시용 3D 실험실 체험 |

## 실행

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt   # macOS/Linux: .venv/bin/python
```

데이터는 [rxn4chemistry/rxn_yields](https://github.com/rxn4chemistry/rxn_yields)에서 받아 `reaction/data/`에 둡니다(git 제외). 명령은 레포 루트에서 실행합니다. `python reaction/demo_data.py`로 대시보드·데모 데이터를 만든 뒤 `index.html`을 브라우저로 엽니다(분자 뷰어는 인터넷 필요).

이전 탐색 연구(페로브스카이트 PCE, 결정 합성 RAPID, 전해질)는 `archive-all-studies` 태그에 보관되어 있습니다.
