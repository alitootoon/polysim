# Missing-modality + cross-lingual face–voice identification — final code


## Files
| file | what |
|------|------|
| `data.py` | shared: `Config`, `RealEmbDataset`, loaders, and the `report_p3p6` evaluation harness |
| `generative.py` | **Approach 1** — generative cross-modal imputation (hallucinates the missing modality) |
| `fop_msm.py` | **Approach 2** — FOP + MSM alignment, no imputation (**proposed / best**) |

## Run
Requires `torch` + `numpy`, and the `data/` folder (feature_tracker CSVs +
`facenetfeats/` + `ecappafeats/`) one level up from `final/`.

```bash
cd final
python generative.py     # Approach 1  -> P3-P6 table
python fop_msm.py         # Approach 2  -> P3-P6 table
```

Each prints per-direction and averaged accuracy over 3 seeds. Two flags:

```bash
python fop_msm.py --voice-feat-dir campplusfeats   # CAM++ ablation
python generative.py --seeds 42                     # single seed (faster)
```

## Voice encoder (CAM++ ablation)
By default the voice branch uses the original 192-D ECAPA features
(`voice_feat_dir="ecappafeats"`), which is what the headline results use. To
run the CAM++ ablation, first extract CAM++ voice features (they mirror the
audio-path layout under `data/campplusfeats/`), then pass the flag:

```bash
python generative.py --voice-feat-dir campplusfeats
python fop_msm.py     --voice-feat-dir campplusfeats
```

Rows whose CAM++ feature is missing (identities without local audio) are
skipped automatically, so this runs on the covered subset. CAM++ improves the
cross-lingual cells (P5/P6) with no in-language cost — a feature swap only, the
model is unchanged. The same flag works for `fop_msm.py`.

## Protocols
One trained model is scored on all four cells (no retraining):

| | language | test modality |
|---|---|---|
| P3 | same | audio + face |
| P4 | same | audio only (face missing) |
| P5 | different | audio + face |
| P6 | different | audio only (face missing) |

## Expected results (3-seed mean, original ECAPA/FaceNet, C=36)
| method | P3 | P4 | P5 | P6 | mean |
|---|---|---|---|---|---|
| Generative (imputation) | 0.921 | 0.779 | 0.748 | 0.528 | 0.744 |
| **FOP + MSM (proposed)** | 0.881 | 0.802 | 0.860 | **0.804** | **0.837** |

The alignment model wins by not imputing: for audio-only it uses the voice
branch directly, avoiding a face hallucinated from a language-shifted voice.
