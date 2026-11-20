#### 3.1.1 Our imputation — `custom_impute()` (설명)

위 셀에서 수정한 부분은 `custom_impute()`와 그 보조 함수뿐이며, Zero/Mean 함수와 `get_input_features()`의 검사(관측 행 보존·유한값·shape)는 제공된 그대로입니다. 사용하는 정보는 **관측된 행(`x_observed[observed_rows]`)과 고정 그래프(`EDGE_INDEX`, `A_SYM`)뿐**이며, `X_FULL`과 모든 Label은 읽지 않습니다.

| 구성 요소 | 내용 | 설정 키 |
|---|---|---|
| **Feature Propagation (FP)** [Rossi et al., 2022] | 결측 행을 0으로 두고 $X \leftarrow PX$ 를 반복하면서 매 단계 관측 행을 원래 값으로 되돌림. 수렴점은 그래프 위에서 관측 특징을 보간하는 **조화 함수(harmonic interpolation)** — Dirichlet energy $\mathrm{tr}(X^\top L X)$ 를 관측값 고정 조건에서 최소화 | `impute="fp"`, `prop_norm`, `prop_steps` |
| **신뢰도 가중 전파 (PCFI-style)** [Um et al., 2023] | 각 노드의 가장 가까운 관측 노드까지 hop 거리 $S_i$ 로 pseudo-confidence $\alpha^{S_i}$ 를 정의하고, 메시지 가중치를 $w_{ij}=\alpha^{S_j-S_i+1}$ 로 두어 **관측 노드에 가까운 이웃의 정보를 더 크게** 반영. 이후 신뢰도가 낮은 노드일수록 양의 상관을 갖는 특징 채널끼리 값을 섞는 inter-channel 보정($\beta$) | `impute="pcfi"`, `alpha`, `beta` |
| **L1 재스케일** | 확산 결과는 여러 관측 벡터의 가중 평균이라 크기가 작아짐 → 결측 행의 L1 norm 을 관측 행 평균 L1 norm 에 맞춤 (원본 스케일 유지, GCN 입력 크기 일관성) | `scale="l1"` |
| **구조 인코딩 (고결측률 전용)** | 99.5% 결측에서는 관측 노드가 약 12개뿐이라 FP 결과가 12개 관측 벡터의 생성공간(rank ≤ 12)에 갇힘. **어떤 관측 노드도 사용하지 않는 특징 열(값이 모두 0인 열)** 에 한해, 결측 행에 정규화 인접행렬의 상위 비자명 고유벡터(그래프 구조만으로 계산)를 기록 → 관측 행은 그대로 두면서 그래프 위치 정보를 추가 | `struct="lap"`, `struct_dim`, `struct_gamma`, `struct_cols="dead"` |

결측률마다 이 구성 요소의 사용 여부와 하이퍼파라미터, GCN 층 수 및 학습 설정을 **Validation Accuracy로만** 선택했습니다(§4).
