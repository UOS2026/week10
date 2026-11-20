# AI Lab #10 — GCN with Missing Node Features (Cora)

제출 파일: [`submission/AILAB_w10_2021440014_김명준.ipynb`](submission/AILAB_w10_2021440014_김명준.ipynb) (실행 결과 + Results Report 포함). 마감 2026-11-26 (목) 14:00.

## 최종 결과 (Test는 모든 설정 확정 후 한 번만 평가)

| 결측률 | Zero | Mean | **Ours** | stronger baseline 대비 |
|---|---:|---:|---:|---:|
| 10% | 81.66 | 81.62 | **82.94** | +1.29 |
| 50% | 79.02 | 78.98 | **81.73** | +2.71 |
| 90% | 68.73 | 69.27 | **79.56** | +10.29 |
| 99.5% | 35.63 | 26.40 | **79.26** | +43.62 |
| 평균 | | | **80.87** | **+14.475 %p** |

Validation 기준 예상 개선폭은 +14.02 %p (seed 42/43/44 평균).

## 방법 요약

- `custom_impute()` ([scripts/impute_code.py](scripts/impute_code.py)): Feature Propagation(관측 행 고정 확산) / PCFI 방식 신뢰도 가중 전파, 결측 행 L1 재스케일, 고결측률(90/99.5%)에서는 관측 노드가 하나도 안 쓰는 열에 정규화 인접행렬 고유벡터 32개(그래프 구조 인코딩)를 기록. 관측 행과 그래프만 사용, 레이블·숨긴 특징 미사용.
- 결측률별 설정: [final/configs_final.json](final/configs_final.json) (3층 / 3층 / 3층 / 4층, 10·50%는 dropout 0.85~0.9 + weight decay 0.01).

## 폴더 구조

| 경로 | 내용 |
|---|---|
| `AILAB_w10.ipynb` | 강사 노트북 (수정 없음, md5 a3155e33…) |
| `scripts/lab.py` | 노트북 프로토콜 셀을 그대로 exec (스윕이 노트북과 같은 분할·마스크·학습 loop 사용) |
| `scripts/stages.py`, `run_stage.py`, `summarize.py` | Validation-only 단계별 탐색 (stage 정의, 실행, 요약) |
| `scripts/make_ladder.py` | `results/ladder/*.csv` 생성 + 결측률별 최종 설정 선택 (CPU 단계 Val 최고) |
| `scripts/build_notebook.py`, `finalize.py`, `nb_cells/`, `report*.md` | 제출 노트북 빌드 (바뀌는 셀 외에는 강사 노트북과 동일함을 assert) |
| `results/stages/*.jsonl` | 모든 학습 3,699회의 Validation 결과 (한 줄 = 한 번 학습) |
| `results/ladder/` | 단계별 표, 전체 변형 표 (노트북 §4.0에서 읽음) |
| `results/gcn_missing_w10/*.pt` | 최종 실행의 36개 checkpoint (성적 확정 전까지 보관) |
| `final/` | prefinal(Test 없음) / final 실행 노트북, 최종 설정 |
| `ubai/` | UBAI sbatch (GPU/CPU 스윕, 노트북 실행) |

## 재현

UBAI `~/ailab_w10`, conda env `w10` (torch 2.6.0, PyG 2.7.0, scipy 1.18):

```bash
sbatch ubai/stage_cpu.sbatch s4_lowrate 60          # 스윕 한 단계 (Validation only)
python scripts/make_ladder.py --write-final final/configs_final.json
python scripts/build_notebook.py final/configs_final.json AILAB_w10_final.ipynb
sbatch ubai/notebook_cpu.sbatch AILAB_w10_final.ipynb AILAB_w10_final_executed.ipynb   # CPU 1스레드, ~7분
python scripts/finalize.py final/AILAB_w10_final_executed.ipynb submission/AILAB_w10_2021440014_김명준.ipynb
```

CPU 1스레드 실행은 결정적이라, 노트북의 Validation 결과 36개가 스윕 수치와 seed 단위까지 같다.
