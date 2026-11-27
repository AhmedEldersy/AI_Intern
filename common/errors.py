class LLMError(Exception):
    pass


class LLMConfigurationError(LLMError):
    pass


class MalformedOutputError(LLMError):
    pass
