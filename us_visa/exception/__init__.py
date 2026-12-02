"""Project exception with the source file and line attached."""

from __future__ import annotations

import sys
from types import TracebackType


def error_message_detail(error: BaseException | str, error_detail: object = sys) -> str:
    """Format an error with the file and line that raised it."""
    exc_tb: TracebackType | None = sys.exc_info()[2]
    if hasattr(error_detail, "exc_info"):
        info = error_detail.exc_info()  # type: ignore[attr-defined]
        if isinstance(info, tuple) and len(info) == 3 and isinstance(info[2], TracebackType):
            exc_tb = info[2]
    if exc_tb is None:
        return str(error)
    frame = exc_tb.tb_frame
    while exc_tb.tb_next is not None:
        exc_tb = exc_tb.tb_next
        frame = exc_tb.tb_frame
    file_name = frame.f_code.co_filename
    return (
        f"Error occurred python script name [{file_name}] "
        f"line number [{exc_tb.tb_lineno}] error message [{error}]"
    )


class USvisaException(Exception):
    """Pipeline exception. The string form includes the failing location."""

    def __init__(self, error_message: BaseException | str, error_detail: object = sys) -> None:
        super().__init__(str(error_message))
        self.error_message = error_message_detail(error_message, error_detail=error_detail)

    def __str__(self) -> str:
        return self.error_message


class ModelNotReadyError(USvisaException):
    """Raised when inference is requested and no model artifact can be loaded."""

    def __init__(self, error_message: str) -> None:
        super().__init__(error_message, sys)
        self.error_message = str(error_message)

    def __str__(self) -> str:
        return self.error_message
