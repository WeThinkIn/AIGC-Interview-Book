class Logger:
    def __init__(self):
        self.allowed = {}

    def shouldPrintMessage(self, timestamp, message):
        if timestamp < self.allowed.get(message, 0):
            return False
        self.allowed[message] = timestamp + 10
        return True
