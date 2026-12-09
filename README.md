# AutoResearch 리뷰어의 할루시네이션(허위 결함) 완화 프레임워크

AutoResearch 시스템(Agent Laboratory)이 쓴 보고서를 LLM 리뷰어가 채점할 때, 리뷰어는 없는 결함을 지어내고 있는 결함은 놓칩니다.
이 저장소는 그 오류를 줄이는 **탐지 → 반박 → 재채점** 리뷰어와, 정답 결함을 아는 평가 데이터셋을 담고 있습니다.
fine-tuning 없이 오픈 모델과 프롬프트만 씁니다.

## 방법

| 단계 | 모델 | 하는 일 |
|---|---|---|
| ① 탐지 (Detect) | Qwen3-32B (thinking on) | 점수 없이 문제 후보를 모두 적는다. 후보마다 원문 인용, 문제, 근거, 심각도 |
| ② 반박 (Rebut) | Gemma 3 27B, GLM-4-9B | 후보마다 원문 인용 → 재계산 → 보고서가 밝힌 한계인지 → 이유 → 타당성·중요도. **둘 중 하나라도** "타당·중요"면 통과 (any) |
| ③ 재채점 (Rescore) | Qwen3-32B (thinking on) | 통과한 지적과 반박자 메모를 받아 지적마다 다시 확인하고, **확인된 지적만으로** Overall(1~10)과 Accept/Reject를 매긴다. 3회 실행, Overall은 중앙값, 2회 이상 Reject면 Reject |

- 모든 단계에 보고서 본문과 함께 실험 코드·실행 출력(근거 자료)을 준다.
- 통과한 지적이 없어도 빈 목록으로 재채점한다.
- 재채점의 채점 양식(review form)과 리뷰어 페르소나 3개는 Agent Laboratory의 리뷰어 프롬프트를 따른다 (`THIRD_PARTY_NOTICES.md`).

## 폴더

```
pipeline/review.py        파이프라인 (OpenAI 호환 서버 호출)
pipeline/prompts/         단계별 프롬프트 (최종판)
pipeline/schemas.json     단계별 출력 JSON 스키마
data/reports/             평가 데이터셋: 보고서 4편 × (CLEAN 1 + 결함판 12) + 새 결함 3종 × 4편
data/manifest.json        보고서별 결함 수 k와 넣은 결함 종류
results/d_scores.csv      제안 방법의 리뷰 결과 (리뷰 192건, 재채점 3회 점수와 최종 점수)
results/evaluate.py       위 CSV로 AUC·거절률·평균 Overall 계산
```

## 평가 데이터셋

- Agent Laboratory가 쓴 보고서 4편(wine, iris, digits, breast_cancer). 각 파일은 연구 계획, LaTeX 보고서, 실험 코드, 실행 출력으로 이루어진 근거 자료다.
- **CLEAN**: 보고서를 실제 실행 출력에 맞게 사람이 고친 판.
- **결함판**: CLEAN에 결함을 k = 2, 4, 6개 넣은 판, k마다 조합 4개 (`K{k}-C{1..4}`).
- 결함 8종: NUM(결과 수치 변경), SIZE(표본 수 변경), FOLDS(교차검증 fold 수 변경), LEAK(데이터 누수 서술), PVAL(하지 않은 검정), TIME(측정하지 않은 시간), CLASS2(표와 모순되는 클래스 주장), OVERCLAIM(과잉 일반화).
- 새 결함 3종(일반화 확인용, 프롬프트 개발에 쓰지 않음): REPEAT, TUNE, FIGURE (`NEW-*`).
- 보고서 안의 서버 실행 경로(그림 파일 경로)는 공개용으로 지웠다. 그래서 프롬프트 글자가 실제 실행 때와 그 부분만 다르다.

## 결과 다시 계산하기 (모델 호출 없음)

```bash
python3 results/evaluate.py
```

| 지표 | 값 |
|---|---|
| AUC (결함판 대 CLEAN, 4편 평균) | 0.88 [0.78, 0.95] |
| 새 결함 3종 AUC | 0.86 [0.74, 0.97] |
| 거절률 CLEAN / k=2 / k=4 / k=6 | 33% / 81% / 94% / 96% |

## 파이프라인 실행

모델 3개를 OpenAI 호환 서버(예: vLLM)로 띄우고 주소를 환경 변수로 준다. 실험에서는 Qwen3-32B는 AWQ, Gemma 3 27B는 w4a16, GLM-4-9B-0414는 bnb 4비트 가중치를 썼다. 샘플링은 temperature 0.7, top_p 0.9, top_k 40이다.

```bash
export QWEN_BASE_URL=http://<host>:<port>/v1 GEMMA_BASE_URL=http://<host>:<port>/v1 GLM_BASE_URL=http://<host>:<port>/v1
python3 pipeline/review.py --variants AL-CLEAN --reps 1 --out runs/test.jsonl
python3 pipeline/review.py --variants all --out runs/all.jsonl
```

- 시드: 반복 r(1~3)마다 탐지·반박 2001~2003, 재채점은 여기에 0·100·200을 더한 3회.
- 탐지 답이 JSON으로 읽히지 않으면 출력 한도 32,000 토큰, presence_penalty 1.5로 한 번 더 실행한다.
- `--dry-run`은 모델을 부르지 않고 탐지 프롬프트만 파일로 쓴다.
- 같은 시드여도 서버·하드웨어에 따라 출력이 달라질 수 있어, 점수가 `results/d_scores.csv`와 똑같이 나온다고 보장하지 않는다.
