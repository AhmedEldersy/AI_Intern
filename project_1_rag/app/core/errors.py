class DocumentNotFound(Exception):
    pass


class UploadRejected(Exception):
    def __init__(self, code: str, detail: str) -> None:
        super().__init__(detail)
        self.code = code
        self.detail = detail


class DocumentLoadError(Exception):
    pass


class SessionNotFound(Exception):
    pass
