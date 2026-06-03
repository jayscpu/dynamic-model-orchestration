## Dynamic Model Orchestration via Scene Complexity Forecasting in Edge Vision

Code, results, and deployed model accompanying this work. The system computes 29
handcrafted spatial features from raw video frames and passes them to an LSTM
encoder–decoder, which forecasts the detection-quality recovery achievable by promoting
to a more capable YOLO11 tier over the next decision window. A min-gain threshold
controller then selects the most efficient tier whose predicted recovery exceeds a
calibrated threshold. The full pipeline operates end-to-end on a Jetson Orin Nano at
a 1 fps decision rate.

**Result:** +16.7% mean system energy saving across five unseen intersections at a mean
added miss rate of +0.051.


### Data

The pipeline expects the
[Bellevue Traffic Video Dataset](https://www.kaggle.com/datasets/baborowski/bellevue-traffic-video)
(five intersections, 1280×720 @ 30 fps). Raw videos are not included. To reproduce from
scratch, run the pipeline scripts in order — each stage produces the input for the next.
To skip extraction, point the env vars (`$ECHO_FEATURES_CSV`, `$ECHO_BOX_DIR`,
`$ECHO_AUG_PATH`) at pre-built files.

### Structure

```
pipeline/       Core pipeline, numbered in execution order
  01_extract_95_features.py     raw video → 95 per-frame features
  02_extract_boxes.py           raw video → YOLO detection boxes (4 tiers)
  03_feature_selection.py       permutation importance → top-40 subset
  04_loo_training.py            5-fold × 3-seed LOO-CV at 1 fps
  05_controller.py              min-gain threshold tuning + evaluation
  deployed_29_features.txt      the 29 features used in the deployed system

analysis/       Analysis and ablations
  w_sweep.py                    energy-weight W frontier (§5.3.2)
  compute_spearman.py           Spearman rank correlations (§5.1)
  cohens_d.py                   distribution shift analysis (§4.6.2)
  criterion_robustness.py       k=40 robustness check (§4.4)
  diagnostic_coco_buckets.py    COCO sign-flip diagnostic (§4.2.4)
  clipping/                     recovery clipping ablation (§5.3.1)

deployment/     On-device demo and model export
  demo.py                       live Jetson demonstrator
  demo_utils.py                 YOLO pre/post-processing utilities
  export_deploy_ne12th.py       builds the deployment bundle
  verify_deploy_ne12th.py       checks bundle reproduces LOO predictions
  deploy_NE12th/                deployed model (lstm.pt, scaler, thresholds)

results/        Cached outputs — every number traces here
  predictions/                  15 raw LOO prediction CSVs (5 folds × 3 seeds)
```
