# Model card

## Intended use

The model estimates which historical EasyVisa label, `Certified` or `Denied`, is closer to a petition described by the training features. It is a portfolio demonstration of a training and serving pipeline.

It is not an authorized visa assessment system. It does not provide immigration or legal advice, an official decision, or a guaranteed outcome. A `Certified` prediction means class 0, the historical approval label in this table. It is not an approval.

## Training data

The training table is the public EasyVisa extract described in `docs/data_dictionary.md`. It is a historical, imbalanced classification set. It does not include the petition text, the applicant's identity, the adjudicator, or the year of the decision. Those omissions limit what the model can represent.

Thirty-three employer headcounts are negative. They remain in training because they are part of the published table. The API rejects a new headcount below 1.

## Method

1. Stratified 80/20 split with seed 42.
2. Schema checks and an Evidently data-drift report. Drift does not block training unless `FAIL_ON_DATA_DRIFT=true`.
3. `company_age` is derived, then `case_id` and `yr_of_estab` are dropped.
4. A column transformer one-hot encodes continent, wage unit, and region; ordinal-encodes experience, training, full-time status, and education; power-transforms employee count and company age; and standard-scales the numeric block. The power-transformed columns are also inside that numeric block. This overlap is inherited from the original pipeline.
5. `SMOTEENN` resamples the transformed training matrix only.
6. Grid search over `KNeighborsClassifier` and `RandomForestClassifier`, using the grids in `config/model.yaml`. Selection uses cross-validated accuracy. The default gate is 0.6.
7. The saved test metrics are computed on the unresampled test matrix. F1 treats Denied as the positive class.
8. A production model is replaced only when test F1 improves by at least 0.02.

Education codes follow scikit-learn's default alphabetical order: `Bachelor's`, `Doctorate`, `High School`, `Master's`. That order is not an education scale. It is unchanged so the feature space stays comparable to the original project.

Wage is not converted to a common unit. An hourly wage and a yearly wage can both be the number 100. The unit is a separate one-hot feature, which does not by itself make the magnitudes comparable.

## Verified performance

This repository does not ship a fitted production model and does not publish an EasyVisa accuracy figure.

The upstream experimentation notebook ended with an accuracy claim computed after `SMOTEENN` had also resampled the evaluation split. That number is not a performance result for this version and is not repeated here.

A training run writes `training_metadata.yaml` beside the model. The metrics in that file are the ones to cite, and only for the split and seed that produced them. Synthetic tests in `tests/` train a reduced forest on generated rows. Their scores are wiring checks, not EasyVisa performance.

## Evaluation outputs

When training completes, the metadata file can contain accuracy, precision, recall, F1, ROC-AUC, and a confusion matrix. ROC-AUC is omitted if the estimator has no probabilities or the test slice has one class. The API returns a class probability only when the loaded estimator implements `predict_proba`. That value is the estimator's probability for the predicted class. It is not a calibrated probability of an official decision.

## Bias and limitations

Certification rates in the source table differ by continent, education, experience, and region. The model can reproduce those historical differences. That is not evidence that the differences are fair, lawful, or appropriate for a decision.

The table has no protected-class audit beyond the columns it already contains, and this project does not add one. Do not use the score to rank real applicants, to advise an applicant, or to automate an employment-visa decision.

`company_age` moves when the reference year changes. A model trained in one calendar year and served in another, with age recomputed from `yr_of_estab`, is not looking at the same feature the preprocessor saw. The form avoids that by accepting age directly. Keep the training reference year in the metadata and treat a year boundary as a reason to retrain.

## Inappropriate use

- Deciding, recommending, or predicting a real visa application.
- Presenting the output as a government determination.
- Comparing hourly and yearly wages as if they were the same quantity.
- Treating the upstream notebook's resampled accuracy as the accuracy of this system.
