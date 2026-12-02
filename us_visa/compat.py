"""Work around a Python 3.11.0 standard-library bug.

Evidently 0.4 subscripts a nested typing alias while it is imported. Python
3.11.0 raises ``KeyError: ~TResult`` for that alias. The failure was fixed in
later 3.11 releases. This patch applies only on 3.11.0, and only when
subscripting would otherwise raise that error.
"""

from __future__ import annotations

import sys


def ensure_evidently_importable() -> None:
    """Allow Evidently to import on Python 3.11.0."""
    if sys.version_info[:3] != (3, 11, 0):
        return
    import typing

    generic_alias = typing._GenericAlias  # type: ignore[attr-defined]
    current = generic_alias.__getitem__
    if getattr(current, "_visa_compat", False):
        return
    original = current

    def _patched_getitem(self, args):  # type: ignore[no-untyped-def]
        try:
            return original(self, args)
        except KeyError:
            return list

    _patched_getitem._visa_compat = True  # type: ignore[attr-defined]
    generic_alias.__getitem__ = _patched_getitem
