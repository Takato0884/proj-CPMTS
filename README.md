# CPMTS: Collision Probability Matched Temperature Scaling

Code for the paper *Quantifying Model Uncertainty in Personalized Emotion Prediction Tasks Under
Intrarater Label Uncertainty* (Takato Hayashi, Shogo Okada, Hiromi Narimatsu, Akisato Kimura, Shiro Kumano).

The same rater may give different emotion ratings when rating the same stimulus again. CPMTS measures
how well a model captures this intrarater label uncertainty from only a few observed labels:

1. **Calibration.** A single temperature is fitted on the validation set so that the collision
   probability of the predictive distribution, `E[Σ_k q_k²]`, equals its expected agreement with the
   observed label, `E[q_y]`.
2. **Quantification.** Model uncertainty is estimated as the test-retest reliability (TRR) of the
   validation set minus the collision probability of the calibrated predictive distribution.

## Setup

Tested with Python 3.12, PyTorch 2.5.1 (CUDA 12.4) and an RTX 3090.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`extract_features.py` downloads the pretrained feature extractors on first use. For music
([MERT-v1-330M](https://huggingface.co/m-a-p/MERT-v1-330M), pinned revision), this runs the model code
of its Hugging Face repository.

## Data

The processed face and music datasets (`cpmts-data.zip`, 6.8 MB) are available at
https://jstorage.app.box.com/s/a4erjktz8hhnxvsvtuvu5o046rih1c0g. The link is protected by a password,
which is currently given only to the reviewers of the paper. Unzip the archive in the repository root
so that the files are in `data/face/` and `data/music/`:

```bash
unzip cpmts-data.zip
```

The processed data contain the first and second ratings, the true distributions of the synthetic data,
the cross-validation folds and the stimulus features, so training and evaluation need no raw data.
Raters are identified only by sequential numbers. See [Data terms of use](#data-terms-of-use).

IEMOCAP (Appendix G) is not included because it is distributed under its own license. It is available
from its authors (https://sail.usc.edu/iemocap/). It is optional: without `data/speech/`, `run_all.sh`
skips it together with Table VI and the IEMOCAP numbers of Appendix G.

### Building the datasets from raw data

The raw ratings and stimuli are not distributed at present. `create_dataset.py` and
`extract_features.py` build `data/` from them, placed as follows:

```
raw-data/
├── face/
│   ├── stimuli/<stimulus_id>.jpg       120 facial images
│   ├── ratings/valence.csv, arousal.csv  subj_id, stimulus_id, trial, response (0-4)
│   └── irt/<label>_pred_probs.csv      IRT distribution of each rating row: response, pred_probs_1..5
├── music/
│   ├── stimuli/<file>                  640 music clips
│   ├── ratings/ratings.csv             subj_id, clip_id, file, round, valence, arousal (1-5)
│   └── irt/<label>_pred_probs.csv
└── speech/                             IEMOCAP_full_release (Appendix G)
```

For each rater and stimulus, the earlier `trial` (face) or `round` (music) is the first rating and
the later one, if any, the second. The rows of `irt/*_pred_probs.csv` are in the order of the rating rows.
If you have `data/` already, skip these two steps.

## Usage

Run every step from the repository root:

```bash
./run_all.sh
```

Finished training runs are skipped, so the script can be stopped and restarted. The steps are:

| Step | Command | Output |
|---|---|---|
| 1 | `python src/create_dataset.py --domain face music speech` | `data/<domain>/` |
| 2 | `python src/extract_features.py --domain face music speech` | `data/<domain>/features.json` |
| 3 | `python src/train.py --domain face music speech` | `output/results/` |
| 4 | `python src/train.py --method ce --seed <43-46>` | `output/results/` |
| 5 | `python src/train.py --domain face --dataset SIM --method ce --name ce_history --lr 1e-5 --epochs 200 --patience 0 --track` | `output/results/` |
| 6 | `python src/evaluate.py` | `output/tables/` |
| 7 | `python src/analyze.py all` | `output/figures/` |

Step 3 trains the four base models (CE, MC Dropout, Ensemble, CPML) for each condition: domain
(`face`, `music`, `speech`), dataset (`REA`: real labels, `SIM`: synthetic labels with known
distributions; `speech` has `REA` only) and label (`valence`, `arousal`). The options `--domain`,
`--dataset`, `--label` and `--method` restrict the conditions. Post-hoc calibration is applied in steps 6
and 7, so it needs no separate step.

| Paper | Command |
|---|---|
| Table II | `analyze.py trr` |
| Table III | `evaluate.py real` |
| Table IV | `evaluate.py synthetic` |
| Table V | `evaluate.py posthoc` |
| Fig. 3 | `analyze.py labels` |
| Fig. 5 | `analyze.py history` |
| Fig. 6 | `analyze.py val-size` |
| Appendix F, Fig. 7 | `analyze.py seeds` |
| Appendix G, Table VI | `evaluate.py iemocap`, `analyze.py trr`, `analyze.py evaluators` |

## Notes

- Labels are 0-4 in `data/` and the code, corresponding to the ratings 1-5 in the paper.
- Folds are made at the stimulus level (IEMOCAP: at the session level). In the music data, stimuli
  with fewer than three second ratings are never placed in a validation set and are used for training.
- Every random seed is 42 unless stated otherwise: data creation (`create_dataset.py --seed`), training
  (`train.py --seed`) and the choice of stimuli in Fig. 6.
- The temperatures are fitted to convergence: Temp. minimizes the cross-entropy; CPMTS takes the
  smallest temperature at which the CPM gap is zero.

## License

The code is released under the MIT License (see `LICENSE`). The datasets are not covered by it.

### Data terms of use

The datasets in `cpmts-data.zip` may be used only for non-commercial academic research and education,
subject to the following conditions:

- Do not redistribute the datasets or any part of them, in original or modified form, to third
  parties. Share the download link instead.
- Do not attempt to identify the raters.
- Cite the paper in any publication that uses the datasets.

The datasets are provided as is, without warranty of any kind. For other uses, contact the authors.
