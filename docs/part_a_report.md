# Part A: Numerical regression

The experiment predicts final course grade `G3` on a 0-20 scale using UCI Student
Performance records. Results are exported to `part_a_numerical/results/`.

## Data and split

There are 1044 course records: 395 math and 649 Portuguese. After adding `course`,
there are 15 numeric and 18 categorical inputs. No missing cells or exact duplicate
rows were found. The 53 zero final grades are retained; the supplied attribute
reference does not establish why individual grades are zero.

Matching 13 background attributes produces 662 groups, with 751 records in repeated
groups. These are approximate groups, not verified student identities: keys may
collide. GroupShuffleSplit keeps each matching key inside a single subset.

| Subset | Records | Matching groups |
|---|---:|---:|
| Train | 732 | 463 |
| Validation | 151 | 99 |
| Test | 161 | 100 |

Full-data EDA is descriptive. Preprocessing and estimators fit on the designated
training subset. Numeric inputs use median imputation and StandardScaler;
categorical inputs use mode imputation and OneHotEncoder. The encoded training
matrix has 60 columns. Treating ordinal codes as numeric assumes equal spacing.

## Selection and results

Ridge alpha is selected from 25 logarithmically spaced values between 0.001 and 1000.
KNN tries 160 combinations: k=1..40, uniform/distance weights and p=1/2.
Unrounded validation RMSE selects the final candidate. Candidates are then refitted
on the 883 train + validation records before test evaluation.

| Candidate | Validation RMSE | Test MAE | Test RMSE | Test R2 |
|---|---:|---:|---:|---:|
| OLS | 1.4542 | 1.0248 | 1.5233 | 0.8289 |
| Ridge, alpha=17.78 | 1.4476 | 1.0056 | 1.5101 | 0.8318 |
| KNN, k=5, distance, p=2 | 1.9934 | 1.5616 | 2.1106 | 0.6715 |
| Mean of train + validation | - | 2.8268 | 3.7121 | -0.0163 |

Ridge is selected on validation performance. Its improvement over OLS is small.
Previous-period grades are highly predictive, so these results apply after `G2`
is available. They do not measure prediction before the course begins.

## Additional experiments

| Experiment | Test MAE | Test RMSE | Test R2 |
|---|---:|---:|---:|
| OLS without G1/G2 | 2.611 | 3.534 | 0.079 |
| KNN without G1/G2, k=16, distance, p=1 | 2.587 | 3.510 | 0.091 |
| NumPy gradient descent | 1.0248 | 1.5233 | 0.8289 |
| Equal-weight OLS + KNN voting | 1.087 | 1.552 | 0.822 |

Background-only models explain little of the held-out grade variation. NumPy gradient
descent uses learning rate 0.05 and 4000 iterations and closely matches OLS predictions.
Redundant one-hot columns prevent unique identification of the OLS coefficients.
Equal-weight voting does not improve on the selected Ridge model.

## Limitations and export

The grouping key is approximate and the data covers only two schools. Ordinal encoding
and the cause of zero grades warrant further study. Irrelevant dimensions and distance
choice may contribute to KNN's lower score; this experiment does not isolate those causes.
Further model development should use validation data and a new final holdout.

Exported models contain the full fitted pipeline. Input defaults and category choices
come from train + validation. The GUI clips displayed grades to 0-20, while the tables
above evaluate raw predictions. The short form uses defaults for unshown features, so
it does not represent a fully specified student record.
