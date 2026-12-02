# Data dictionary

Source file: `notebooks/Visadataset.csv`.

The table is the public EasyVisa extract distributed on Kaggle as the EasyVisa dataset: <https://www.kaggle.com/datasets/moro23/easyvisa-dataset>. This repository does not claim a relationship with USCIS or the Department of Labor. The file has 25,480 rows and 12 columns. In the copy stored here there are no null cells and no duplicate `case_id` values. Thirty-three rows have a negative `no_of_employees` value. The establishment year ranges from 1800 to 2016. Prevailing wage ranges from about 2.14 to about 319,210, and the unit is a separate column.

`Certified` appears 17,018 times and `Denied` appears 8,462 times.

| Column | Type in the CSV | Role |
| --- | --- | --- |
| `case_id` | text | Petition identifier. Dropped before training. Excluded from drift. |
| `continent` | category | Employee continent. One-hot encoded. |
| `education_of_employee` | category | `High School`, `Bachelor's`, `Master's`, `Doctorate`. Ordinal-encoded in alphabetical order, which is not an education ranking. |
| `has_job_experience` | `Y` or `N` | Ordinal-encoded. |
| `requires_job_training` | `Y` or `N` | Ordinal-encoded. |
| `no_of_employees` | integer | Power-transformed and also included in the scaled numeric block. |
| `yr_of_estab` | integer | Used only to compute `company_age`, then dropped. |
| `region_of_employment` | category | `Island`, `Midwest`, `Northeast`, `South`, `West`. One-hot encoded. |
| `prevailing_wage` | float | Scaled. Not converted across wage units. |
| `unit_of_wage` | category | `Hour`, `Week`, `Month`, `Year`. One-hot encoded. |
| `full_time_position` | `Y` or `N` | Ordinal-encoded. |
| `case_status` | category | Target. `Certified` = 0, `Denied` = 1. |

`company_age` is not a source column. Training sets it to `REFERENCE_YEAR - yr_of_estab`. When `REFERENCE_YEAR` is unset, the calendar year at training time is used. The prediction form asks for company age directly, because the client does not send `yr_of_estab`.

The prediction contract is the ten fields in `us_visa.constants.MODEL_INPUT_FEATURES`.
