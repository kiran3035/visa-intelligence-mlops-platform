"""Label definitions shared by training, evaluation, and the API.

The source target ``case_status`` has two historical outcomes. ``Certified``
is encoded as 0 and ``Denied`` as 1, which is the mapping used by the original
``TargetValueMapping`` and by the experimentation notebook. Class 1 is not an
approval.
"""

from __future__ import annotations

CERTIFIED: int = 0
DENIED: int = 1

LABEL_BY_VALUE: dict[int, str] = {CERTIFIED: "Certified", DENIED: "Denied"}
VALUE_BY_LABEL: dict[str, int] = {"Certified": CERTIFIED, "Denied": DENIED}

DISCLAIMER: str = (
    "This application is an educational machine learning demonstration. "
    "It does not provide immigration or legal advice, official decisions, "
    "or guaranteed visa outcomes."
)


def interpret_prediction(value: int) -> str:
    """Return the historical label for a model class id.

    Raises:
        ValueError: The class id is not part of the training encoding.
    """
    try:
        return LABEL_BY_VALUE[int(value)]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Unsupported prediction value: {value}") from exc
