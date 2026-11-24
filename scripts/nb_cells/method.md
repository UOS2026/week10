#### 3.1.1 우리 imputation 설명 (`custom_impute()`)

위 셀에서 고친 건 `custom_impute()`와 그 보조 함수뿐이다. Zero/Mean 함수와 `get_input_features()`의 검사(관측 행 유지, 유한값, shape)는 그대로 두었다. 관측된 행(`x_observed[observed_rows]`)과 고정 그래프(`EDGE_INDEX`, `A_SYM`)만 쓰고, `X_FULL`이나 레이블은 읽지 않는다.

| 구성 | 하는 일 | 설정 키 |
|---|---|---|
| FP [Rossi et al., 2022] | 빈 노드를 0으로 두고 이웃 평균을 반복해서 취한다. 매번 관측 노드는 원래 값으로 되돌린다 | `impute="fp"`, `prop_norm`, `prop_steps` |
| PCFI 방식 [Um et al., 2023] | 관측 노드까지의 거리를 신뢰도로 보고 가까운 이웃의 값을 더 믿는다(`alpha`). 신뢰도가 낮은 노드는 상관 있는 단어 열끼리 값을 조금 섞는다(`beta`) | `impute="pcfi"`, `alpha`, `beta` |
| L1 재스케일 | 퍼뜨린 값은 크기가 작아지니까 빈 노드의 L1 합을 관측 노드 평균에 맞춘다 | `scale="l1"` |
| 구조 인코딩 (90/99.5%) | 관측 노드가 아무도 안 쓰는 단어 열에만, 빈 노드 쪽에 그래프 고유벡터를 적어 넣는다. 관측 노드 값은 그대로다 | `struct="lap"`, `struct_dim`, `struct_gamma`, `struct_cols="dead"` |

결측률마다 무엇을 쓸지, 하이퍼파라미터와 층 수, 학습 설정은 Validation으로만 골랐다(4장).
