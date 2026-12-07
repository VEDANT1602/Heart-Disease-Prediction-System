# Patient-level holdout for image and tabular classification

The original notebook fitted the image encoder on every labeled image and split the data only when it reached XGBoost. A patient in the downstream validation set could therefore have helped train the feature extractor. That ordering makes the evaluation unreliable. The [archived notebook](multi-modal%20heart%20disease%20prediction.ipynb) is preserved so the original workflow can be inspected.

The corrected [CPU training script](patient_holdout.py) allocates patients to train and holdout groups before any fit. A CNN with a separate binary head learns a 64-value embedding from training images. XGBoost then sees the training embeddings alongside age, blood pressure and cholesterol. Each image travels with its own row’s tabular fields through extraction. The holdout is evaluated after both fits.

## Reproduce the split checks

Does the image add anything beyond the three tabular measurements? The script now scores three alternatives on the same held-out patients. One always predicts the most frequent training label. A second fits XGBoost on the tabular fields alone. The third adds the image embedding. The output gives the confusion counts for each, so a higher accuracy can be traced back to the rows that changed class. The synthetic test exercises that comparison. A clinical performance estimate still requires labeled scans from real patients.

```bash
python -m pip install numpy pandas pillow scikit-learn torch xgboost
python -m unittest -v test_patient_holdout
```

The [regressions](test_patient_holdout.py) generate 40 artificial images representing two visits for each of 20 fictional patients. They check patient separation, reject an image path assigned to different people, verify image/row alignment after shuffling, and fit both model stages on the synthetic fixture.

For a compatible local dataset, run `python patient_holdout.py path/to/scans.csv`. Required columns are `patient_id`, `image_path`, `age`, `bp`, `cholesterol` and binary `label`. Relative image paths resolve beside the CSV. The printed denominator is the number of holdout rows, so a patient with multiple scans contributes multiple observations. Only generated images were used for the regression checks. A clinical dataset, external evaluation and evidence of clinical utility are outside the scope of this example.
