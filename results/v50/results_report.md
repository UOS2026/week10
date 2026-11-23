## 6. Results Report — v50

### 0. 실험 범위

이 버전은 고정 Cora LCC, 분할, structural missingness 및 seed 42/43/44에서
관측 특징과 그래프만 사용하는 imputation을 비교했다. GCN 연산·ReLU·64차원과
Zero/Mean Baseline 설정은 원본 그대로이다. 후보별 세 seed의 평균 Validation
Accuracy를 최대화했고, 동률에는 평균 Validation loss를 사용했다.

### 1. 이번 버전의 가설

직전까지의 결측률별 최고 모델을 포함해 최종 Validation 후보를 비교한다. 학습 중 dropout 일정, weight decay, optimizer를 제한적으로 확인하고 네 결측률과 세 seed의 선택·Baseline checkpoint 36개를 보관한다.

### 2. Validation으로 선택한 설정

| 결측률 | 선택 실험 | Validation Accuracy (%) | Imputer | Steps | Layers | Optimizer | LR | Dropout | WD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10.0% | previous_selected | 83.505 ± 0.957 | word_cooccurrence | 20 | 3 | nadam | 0.0035 | 0.5 | 0.005 |
| 50.0% | previous_selected | 82.917 ± 0.370 | blend | 16 | 3 | adam | 0.005 | 0.42 | 0.002 |
| 90.0% | previous_selected | 80.686 ± 0.877 | fp | 20 | 3 | adamw | 0.005 | 0.65 | 0.001 |
| 99.5% | previous_selected | 78.676 ± 2.117 | soft_rank | 20 | 5 | adam | 0.003 | 0.63 | 0.001 |

평균 선택 Validation Accuracy는 **81.446%**이다. 표준편차는 세 seed 간 표본 SD이며 신뢰구간이 아니다. 같은 Validation을 반복해서 선택했으므로 선택 편향이 남는다.

| 결측률 | 직전 선택 (%) | 최고 신규 후보 | 후보 정확도 (%) | 선택 정확도 변화 (%p) |
| --- | --- | --- | --- | --- |
| 10.0% | 83.505 | final_dropout_transition | 83.211 | +0.000 |
| 50.0% | 82.917 | final_moderate_wd | 82.892 | +0.000 |
| 90.0% | 80.686 | final_high_nadam | 80.196 | +0.000 |
| 99.5% | 78.676 | final_extreme_clip | 78.333 | +0.000 |

### 3. 구현과 정보 경계

Feature Propagation은 그래프 확산 후 관측 행을 원래 값으로 복구한다. 정규화 변형은 같은 그래프에서 전파한 관측 질량으로 나누어 희박한 관측의 감쇠를 보정한다. 모든 전처리와 imputation은 숨긴 원본 특징과 label을 읽지 않는다. 분류 loss는 Train label만 사용한다. 고정된 입력·그래프·분할·설정·학습 구현이 같은 fit만 검증 가능한 cache로 재사용했다. 최종 평가를 위한 36개 checkpoint는 이 버전의 결과 폴더에 별도로 보관했다.

이번 실행의 fit 호출 60개 중 새 학습 12개, 검증된 재사용 48개이다. 전체 후보와 seed별 결과는 `experiment_fold_results.csv`, 선택 설정은 `selected_configs.json`, 학습 곡선은 `learning_history.csv`에 저장했다.

### 4. 최종 Test

이 노트북에는 Validation 실행 결과만 포함되어 있다.

### 5. 해석의 한계

관측 수가 극히 적으면 feature 의미를 복원할 정보가 부족할 수 있다. 분류 정확도의 개선이 실제 숨긴 특징 복원 오차의 개선을 증명하지는 않는다. 후보 간 학습 길이와 규제가 다르므로 점수 차이 전부를 imputation 한 요소의 효과로 해석하지 않는다. 실험은 Test를 보지 않고 다음 버전의 가설을 정하는 데 사용했다.

### References

- Rossi et al., [Feature Propagation](https://arxiv.org/abs/2111.12128), 2022.
- Kipf and Welling, [GCN](https://arxiv.org/abs/1609.02907), ICLR 2017.
