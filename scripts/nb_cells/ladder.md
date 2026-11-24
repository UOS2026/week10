### 4.0 Validation 실험 기록

이 노트북을 돌리기 전에 UBAI 서버에서 스크립트로 설정을 탐색했다. 스크립트는 이 노트북의 프로토콜 셀(setup, Cora 로더, 분할과 마스크, `get_input_features()`, `fit_one_gcn()`)을 그대로 실행하기 때문에 아래 셀들과 같은 특징, 초기화, 학습 loop, checkpoint 규칙으로 학습된다. Validation만 봤고 Test 레이블은 읽지 않았다.
점수는 결측률마다 seed 42/43/44의 Best Validation 평균이고, 이 점수가 오를 때만 바꾼 걸 남겼다. 결과는 저장소의 `results/ladder/`(CSV)와 `results/stages/`(학습 한 번당 한 줄)에 있다.

아래 표는 단계마다 무엇을 바꿨는지, 그래프는 결측률별로 Validation이 어떻게 변했는지 보여 준다.
