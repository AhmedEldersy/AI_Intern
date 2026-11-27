class ToolError(Exception):
    def __init__(self, message: str, *, retryable: bool = False, kind: str = "tool_error") -> None:
        super().__init__(message)
        self.message = message
        self.retryable = retryable
        self.kind = kind


class InfeasibleRequest(ToolError):
    def __init__(self, message: str) -> None:
        super().__init__(message, retryable=False, kind="infeasible")
