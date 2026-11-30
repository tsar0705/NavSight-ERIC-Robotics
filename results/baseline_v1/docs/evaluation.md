# Evaluation methodology and evidence

The selected checkpoint is the best validation-fitness result of one 20-epoch CPU transfer-learning
run. All 45 test images are excluded from training, model selection and quantization calibration.
The test split contains 51 cone, 63 barrier and eight stop-sign boxes. Source/class confounding,
possible cross-vocabulary omissions and small sample sizes limit conclusions.

Final comparisons explicitly set `rect=False`, matching square letterboxing at 320 pixels for
PyTorch, ONNX FP32 and ONNX mixed INT8 QDQ. An initial PyTorch evaluation used the library's default
rectangular padding. Its metrics are retained under results/evaluation/initial_rect_default, but
are excluded from final comparisons. This correction standardizes preprocessing rather than tuning
the model. Raw FP32 tensor parity passed before the comparison.

Precision/recall use Ultralytics' smoothed mean-F1 operating point computed on the evaluated split;
they are curve summaries, not the deployed threshold's performance. Reported F1 is the harmonic
mean of macro P/R. AP50 uses IoU .5, while AP50–95 averages .5:.05:.95. scripts/analyze_errors.py
separately analyzes the deployed confidence .25, IoU .5 using descending-confidence greedy matching.
Its small-object diagnostic uses source box height <32 pixels, not COCO AP-small.

Metrics and per-class CSVs are under results/evaluation/{pytorch_test,onnx_test,int8_test}. Curves,
confusion matrices, real sample predictions and deterministic BDD failure examples accompany them.
The local 437-image subset is not an official BDD100K or COCO benchmark; COCO-pretrained features may
already be familiar with the COCO domain. No fabricated physical distance labels are introduced.

Synthetic depth results only validate equations. Physical camera/object measurements are required
before reporting actual distance MAE, RMSE or MAPE. See geometry.md and the candidate capture template.
