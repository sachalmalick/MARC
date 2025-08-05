class NoCodeError(Exception):
    def __init__(self, message):
        super().__init__(message)
        self.message = message

class CodeSyntaxError(Exception):
    def __init__(self, message):
        super().__init__(message)
        self.message = message

class CodeExecutionError(Exception):
    def __init__(self, message):
        super().__init__(message)
        self.message = message

class MissingTagError(Exception):
    def __init__(self, message):
        super().__init__(message)
        self.message = message

class InvalidData(Exception):
    def __init__(self, message):
        super().__init__(message)
        self.message = message

class EvalError(Exception):
    def __init__(self, message):
        super().__init__(message)
        self.message = message

