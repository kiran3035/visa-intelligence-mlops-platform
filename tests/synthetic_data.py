"""Synthetic EasyVisa-shaped rows. These are not the Kaggle table."""

from __future__ import annotations

import numpy as np
import pandas as pd


def synthetic_visa_frame(rows: int = 240, seed: int = 42) -> pd.DataFrame:
    """Build a labeled frame with the real column names and allowed categories.

    ``case_id`` values use the ``SYN`` prefix so they cannot be confused with
    EasyVisa identifiers.
    """
    rng = np.random.default_rng(seed)
    education = np.array(["High School", "Bachelor's", "Master's", "Doctorate"])
    status = rng.choice(["Certified", "Denied"], size=rows, p=[0.67, 0.33])
    return pd.DataFrame(
        {
            "case_id": [f"SYN{index:05d}" for index in range(rows)],
            "continent": rng.choice(
                ["Africa", "Asia", "Europe", "North America", "Oceania", "South America"],
                size=rows,
            ),
            "education_of_employee": rng.choice(education, size=rows),
            "has_job_experience": rng.choice(["Y", "N"], size=rows),
            "requires_job_training": rng.choice(["Y", "N"], size=rows),
            "no_of_employees": rng.integers(15, 4000, size=rows),
            "yr_of_estab": rng.integers(1960, 2014, size=rows),
            "region_of_employment": rng.choice(
                ["Island", "Midwest", "Northeast", "South", "West"], size=rows
            ),
            "prevailing_wage": rng.uniform(5000, 120000, size=rows),
            "unit_of_wage": rng.choice(["Hour", "Week", "Month", "Year"], size=rows),
            "full_time_position": rng.choice(["Y", "N"], size=rows),
            "case_status": status,
        }
    )
