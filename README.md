# Not All Scores Are Equal: Forecasting Cybersickness Severity Across Participants

Code for the paper *Not All Scores Are Equal: Forecasting Cybersickness Severity Across Participants* (submitted to IEEE TVCG).

The same Fast Motion Sickness (FMS) score can mean different levels of sickness for different people. This code forecasts cybersickness with a two-stage pipeline that does not assume FMS scores are comparable across participants:

1. **Stage 1: learning to rank.** Each participant's windows are grouped by FMS level and combined into ranked lists. A list never mixes participants. A multimodal network is trained on these lists with the ListMLE loss.
2. **Stage 2: personalized isotonic recalibration (PIR).** Isotonic regression maps the Stage 1 scores to the FMS scale. The mapping is then shifted to each test participant's reporting level using their first FMS report.

## Files

There is one notebook and one equivalent Python script per backbone. All five share the same pipeline. Only the per-modality encoder differs.

| Backbone | Notebook | Script |
|---|---|---|
| GRU | `vrwalking_gru_listmle.ipynb` | `vrwalking_gru_listmle.py` |
| BiGRU | `vrwalking_bigru_listmle.ipynb` | `vrwalking_bigru_listmle.py` |
| DLinear | `vrwalking_dlinear_listmle.ipynb` | `vrwalking_dlinear_listmle.py` |
| N-BEATS | `vrwalking_nbeats_listmle.ipynb` | `vrwalking_nbeats_listmle.py` |
| N-HiTS | `vrwalking_nhits_listmle.ipynb` | `vrwalking_nhits_listmle.py` |

## Requirements

- Python 3
- TensorFlow 2.x (a GPU is used if available)
- NumPy, pandas, scikit-learn, SciPy

```
pip install tensorflow numpy pandas scikit-learn scipy
```

## Data

The code uses the VRWalking dataset:

> J. N. Setu et al., "Mazed and Confused: A Dataset of Cybersickness, Working Memory, Mental Load, Physical Load, and Attention During a Real Walking Task in VR," IEEE ISMAR 2024.

The dataset is not included in this repository. The code expects one CSV file, resampled to 1 Hz (one row per second per participant), with these columns:

| Group | Columns |
|---|---|
| Participant ID | `Participant` |
| Target | `fms` |
| Eye tracking | `Left_GazeDir_X`, `Left_GazeDir_Y`, `Left_GazeDir_Z`, `Left_PupilSensor_X`, `Left_PupilSensor_Y`, `Left_Diameter`, `Left_Openness`, and the same seven for `Right_` |
| Heart rate | `HR` |
| Skin response | `GSR` |
| Head rotation | `HMDRot_X`, `HMDRot_Y`, `HMDRot_Z`, `HMDRot_W` |

Rows of each participant must be in time order.

## Running

Set the two paths at the top of the notebook or script:

```python
DATA_PATH = "data/vrwalking_preprocessed.csv"
OUTPUT_DIR = "outputs"
```

Then run the notebook, or:

```
python vrwalking_gru_listmle.py
```

Each run performs leave-one-participant-out cross-validation over all participants. The seed is set by `SEED` (default 42). The paper reports the mean over seeds 41, 42 and 43.

## Settings

| Setting | Value |
|---|---|
| Window length / prediction horizon / stride | 60 s / 60 s / 60 s |
| Optimizer | Adam, learning rate 0.001 |
| Batch size | 64 |
| Max epochs | 300, early stopping with patience 15 |
| Validation split | 20% of the training ranked lists |
| Normalization | Min-max per channel, fit on the training participants of each fold |

A time channel (seconds since session start, min-max scaled) is appended to each modality.

## Outputs

Each run writes three files to `OUTPUT_DIR`:

- `*_window_scores.csv`: one row per test window, with the true FMS, the Stage 1 score (`raw_score`) and the final prediction (`pir_score`).
- `*_participant_results.csv`: Spearman correlation and RMSE for each participant.
- `*_summary.txt`: mean Spearman and RMSE over participants.

The first window of each participant is used only to compute the PIR offset, so metrics are computed from the second window onward. Spearman is undefined for participants whose FMS does not change; those participants are excluded from the mean Spearman but kept in the mean RMSE.

## Citation

```
@article{dev2026notallscores,
  title   = {Not All Scores Are Equal: Forecasting Cybersickness Severity Across Participants},
  author  = {Dev, Anjan Kumar and Quarles, John and Tabar, Maryam},
  journal = {IEEE Transactions on Visualization and Computer Graphics},
  year    = {2026},
  note    = {Under review}
}
```

## Contact

Anjan Kumar Dev, University of Texas at San Antonio (anjankumar.dev@my.utsa.edu)
