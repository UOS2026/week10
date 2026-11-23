# Week 10 추가 Validation 실험

v9부터 새로 학습한 결과입니다. 각 점수는 지정된 세 seed의 평균입니다.

| 버전 | 10% | 50% | 90% | 99.5% | 평균 | 신규 학습 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v9 | 83.088 | 82.672 | 80.515 | 77.672 | **80.987** | 117 |
| v10 | 83.088 | 82.696 | 80.515 | 77.672 | **80.993** | 42 |
| v11 | 83.088 | 82.696 | 80.613 | 77.672 | **81.017** | 48 |
| v12 | 83.088 | 82.696 | 80.613 | 77.672 | **81.017** | 36 |
| v13 | 83.088 | 82.696 | 80.613 | 77.672 | **81.017** | 36 |
| v14 | 83.088 | 82.696 | 80.613 | 77.672 | **81.017** | 27 |
| v15 | 83.088 | 82.696 | 80.613 | 77.672 | **81.017** | 30 |
| v16 | 83.088 | 82.696 | 80.613 | 77.672 | **81.017** | 30 |
| v17 | 83.088 | 82.696 | 80.613 | 77.672 | **81.017** | 21 |
| v18 | 83.088 | 82.696 | 80.613 | 78.554 | **81.238** | 9 |
| v19 | 83.088 | 82.696 | 80.613 | 78.554 | **81.238** | 15 |
| v20 | 83.088 | 82.696 | 80.613 | 78.554 | **81.238** | 12 |
| v21 | 83.088 | 82.696 | 80.613 | 78.554 | **81.238** | 18 |
| v22 | 83.088 | 82.696 | 80.613 | 78.554 | **81.238** | 9 |
| v23 | 83.088 | 82.696 | 80.686 | 78.554 | **81.256** | 18 |
| v24 | 83.088 | 82.819 | 80.686 | 78.554 | **81.287** | 15 |
| v25 | 83.088 | 82.819 | 80.686 | 78.554 | **81.287** | 18 |
| v26 | 83.088 | 82.819 | 80.686 | 78.554 | **81.287** | 15 |
| v27 | 83.088 | 82.819 | 80.686 | 78.554 | **81.287** | 12 |
| v28 | 83.088 | 82.819 | 80.686 | 78.578 | **81.293** | 12 |
| v29 | 83.088 | 82.868 | 80.686 | 78.578 | **81.305** | 15 |
| v30 | 83.088 | 82.868 | 80.686 | 78.578 | **81.305** | 21 |

후보는 같은 Validation에서 반복 선택했으므로 근소한 차이는 독립 반복에서 보장되지 않습니다.

- **v9**. Fresh v9 training on the same candidates, splits and seeds. Validation only. 10.0% local_ridge_double, 50.0% local_dropout-0.08, 90.0% local_reg_moderate, 99.5% local_dropout0.08.
- **v10**. Compare nearby diffusion and ridge settings around the fresh v9 winners. 10.0% previous_selected, 50.0% mix_055, 90.0% previous_selected, 99.5% previous_selected.
- **v11**. Adjust the influence of propagated mass and the global observed mean. 10.0% previous_selected, 50.0% slightly_sharpen, 90.0% shrink_mild, 99.5% previous_selected.
- **v12**. Solve screened harmonic diffusion and compare it with finite iteration. 10.0% previous_selected, 50.0% previous_selected, 90.0% previous_selected, 99.5% previous_selected.
- **v13**. Evaluate local and harmonic blends using the strongest prior harmonic candidate. 10.0% previous_selected, 50.0% previous_selected, 90.0% previous_selected, 99.5% previous_selected.
- **v14**. Screened harmonic diffusion and the harmonic blend lost at high missingness. Compare sparse spectral donor neighborhoods with shortest-path weighting, emphasizing 90% and 99.5%. 10.0% previous_selected, 50.0% previous_selected, 90.0% previous_selected, 99.5% previous_selected.
- **v15**. Spectral nearest-donor candidates underperformed at extreme missingness. Hold the selected feature matrix fixed and test learning-rate decay and parameter averaging within the original GCN. 10.0% previous_selected, 50.0% previous_selected, 90.0% previous_selected, 99.5% previous_selected.
- **v16**. EMA and scheduled training lost on every rate, especially 99.5%, so keep original optimization. Reweight only the imputation graph using common neighbors or degree penalties to target irrelevant diffusion across bridges and hubs. 10.0% previous_selected, 50.0% previous_selected, 90.0% previous_selected, 99.5% previous_selected.
- **v17**. Structure-only edge reweighting degraded high-missingness Validation. Preserve the best graph imputer and test observed-only low-rank denoising of its word features. 10.0% previous_selected, 50.0% previous_selected, 90.0% previous_selected, 99.5% previous_selected.
- **v18**. Low-rank projection did not improve accuracy. At 99.5% two seed checkpoints hit epochs 347 and 381 within a 400-epoch budget. Test longer training before further redesigning the imputer. 10.0% previous_selected, 50.0% previous_selected, 90.0% previous_selected, 99.5% extend_epochs_1200.
- **v19**. Longer optimization improved 99.5% Validation by 0.88 percentage points. Keep its longer training and compare adaptive mixtures of short- and long-range observed-feature diffusion. 10.0% previous_selected, 50.0% previous_selected, 90.0% previous_selected, 99.5% previous_selected.
- **v20**. Adaptive short-long mixtures did not beat the longer-trained normalized diffusion. Test depth after raising the previously binding epoch budget; keep the imputation fixed. 10.0% previous_selected, 50.0% previous_selected, 90.0% previous_selected, 99.5% previous_selected.
- **v21**. Revisiting depths did not improve the incumbent. Estimate word frequencies from observed nodes and test vocabulary weighting on missing rows while holding their predicted total mass fixed. 10.0% previous_selected, 50.0% previous_selected, 90.0% previous_selected, 99.5% previous_selected.
- **v22**. Depth and vocabulary weighting did not improve the selected model. Average gradients under independent dropout masks while retaining the same optimizer updates and fixed GCN structure, emphasizing the high-dropout conditions. 10.0% previous_selected, 50.0% previous_selected, 90.0% previous_selected, 99.5% previous_selected.
- **v23**. Averaging dropout gradients did not improve the incumbent. Compare graph contrast enhancement of predicted features against a smoothing control. Preserve observed rows and predicted feature mass. 10.0% previous_selected, 50.0% graph_contrast_0.35, 90.0% graph_contrast_0.3, 99.5% previous_selected.
- **v24**. Mild contrast improved 90% by 0.074 pp, strong contrast degraded it, and all contrast settings hurt at 99.5%. Sweep the narrow region near the 90% improvement and the close 50% result. 10.0% previous_selected, 50.0% contrast_refine_0.52, 90.0% contrast_refine_0.15, 99.5% previous_selected.
- **v25**. Contrast refinement improved 50% but did not improve 90% further. Test input dropout during training while keeping the imputation, original GCN layer computation, and Validation input fixed. 10.0% previous_selected, 50.0% previous_selected, 90.0% previous_selected, 99.5% previous_selected.
- **v26**. Input dropout was not selected. Compare momentum SGD with tuned step sizes against the best Adam/AdamW settings using the same imputed features and GCN. 10.0% previous_selected, 50.0% previous_selected, 90.0% previous_selected, 99.5% previous_selected.
- **v27**. SGD did not replace Adam or AdamW. Since mild graph contrast improved 50% and 90%, compare a different correction signal: propagate actual observed residuals around a smooth initial estimate. 10.0% previous_selected, 50.0% previous_selected, 90.0% previous_selected, 99.5% previous_selected.
- **v28**. Residual correction lost against current diffusion. The earlier LR schedule and EMA experiments stopped at 200–240 epochs, before late peaks at 99.5%. Retest them under the selected long training budget. 10.0% previous_selected, 50.0% previous_selected, 90.0% previous_selected, 99.5% constant_long_patience300.
- **v29**. Longer constant-LR training was better than long cosine and EMA at 99.5%. Retain that setting. Revisit the compact spectral basis at 10%, the walk/ridge mixing ratio at 50%, and regularization after contrast at 90%. 10.0% spectral40, 50.0% contrast_mix063, 90.0% previous_selected, 99.5% previous_selected.
- **v30**. v29 improved 50% through the walk/ridge mixture. Test nearby contrast and regularization settings only, and revisit fixed diffusion length at 99.5% within its longer training regime. Archive the 36 Validation checkpoints. 10.0% previous_selected, 50.0% final_contrast060, 90.0% previous_selected, 99.5% previous_selected.

## v9–v30 추가 실험 결과

새 v9의 평균 Validation Accuracy는 **80.987%**, v30는 **81.305%**였다. 개선폭은 **+0.319%p**이다. 각 결측률에서 seed 42, 43, 44를 모두 사용했다.

| 결측률 | v9 (%) | 최종 (%) | v9 대비 (%p) | 강한 Baseline (%) | Baseline 대비 (%p) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10.0% | 83.088 | 83.088 ± 0.389 | +0.000 | 82.647 | +0.441 |
| 50.0% | 82.672 | 82.868 ± 0.409 | +0.196 | 80.294 | +2.574 |
| 90.0% | 80.515 | 80.686 ± 0.877 | +0.172 | 71.593 | +9.093 |
| 99.5% | 77.672 | 78.578 ± 1.881 | +0.907 | 38.186 | +40.392 |

### 결측률별 선택 설정

- **10.0%** · 스펙트럼 ridge (spectral_dim=40, ridge=0.06). GCN 3층, adamw, LR 0.005, dropout 0.5, weight decay 0.005, 최대 400 epoch, patience 80.
- **50.0%** · 37% 랜덤 워크 커널 (steps=16, alpha=0.92) + 63% 스펙트럼 ridge (spectral_dim=96, ridge=0.03) · power=1.12, graph_contrast=0.6. GCN 3층, adam, LR 0.005, dropout 0.42, weight decay 0.002, 최대 400 epoch, patience 80.
- **90.0%** · Feature Propagation (steps=20) · mean_shrink=0.04, graph_contrast=0.15. GCN 3층, adamw, LR 0.005, dropout 0.65, weight decay 0.001, 최대 400 epoch, patience 80.
- **99.5%** · 관측 질량 정규화 FP (steps=60). GCN 5층, adam, LR 0.003, dropout 0.63, weight decay 0.001, 최대 1500 epoch, patience 300.

### 성능이 오른 단계

- **50.0%** · v24의 `contrast_refine_0.52` +0.123%p, v29의 `contrast_mix063` +0.049%p, v10의 `mix_055` +0.025%p.
- **90.0%** · v11의 `shrink_mild` +0.098%p, v23의 `graph_contrast_0.3` +0.074%p.
- **99.5%** · v18의 `extend_epochs_1200` +0.882%p, v28의 `constant_long_patience300` +0.025%p.

### 개선되지 않은 접근

| 비교 | 결측률 | 직전 선택 (%) | 최고 신규 후보 (%) |
| --- | ---: | ---: | ---: |
| 닫힌형 확산 (v12) | 99.5% | 77.672 | 76.471 |
| 스펙트럼 이웃 (v14) | 99.5% | 77.672 | 73.799 |
| 그래프 재가중 (v16) | 90.0% | 80.613 | 79.853 |
| 저차원 복원값 보정 (v17) | 90.0% | 80.613 | 79.951 |
| dropout 기울기 평균 (v22) | 99.5% | 78.554 | 77.843 |
| 모멘텀 SGD (v26) | 50.0% | 82.819 | 82.770 |
| 잔차 전파 (v27) | 90.0% | 80.686 | 80.417 |

각 단계에서 직전 선택을 다시 후보에 포함했다. Validation을 반복해서 사용했으므로 점수 증가가 독립 평가에서 그대로 재현된다고 볼 수 없다. 여기서는 분류 정확도를 비교했으며 숨긴 특징 원값에 대한 복원 오차는 계산하지 않았다.

