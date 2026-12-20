class CQueue:
    def __init__(self):
        self.inbox = []
        self.outbox = []

    def appendTail(self, value):
        self.inbox.append(value)

    def deleteHead(self):
        if not self.outbox:
            while self.inbox:
                self.outbox.append(self.inbox.pop())
        return self.outbox.pop() if self.outbox else -1
