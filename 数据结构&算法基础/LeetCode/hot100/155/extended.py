class MinStack:
    def __init__(self):
        self.delta = []
        self.minimum = 0

    def push(self, val):
        if not self.delta:
            self.minimum = val
        change = val - self.minimum
        self.delta.append(change)
        if change < 0:
            self.minimum = val

    def pop(self):
        change = self.delta.pop()
        if change < 0:
            self.minimum -= change

    def top(self):
        change = self.delta[-1]
        return self.minimum if change <= 0 else self.minimum + change

    def getMin(self):
        return self.minimum
