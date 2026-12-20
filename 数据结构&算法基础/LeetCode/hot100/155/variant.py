class MinStack:
    def __init__(self):
        self.stack = []

    def push(self, val):
        a = self.stack
        minimum = val if not a or val < a[-1][1] else a[-1][1]
        a.append((val, minimum))

    def pop(self):
        self.stack.pop()

    def top(self):
        return self.stack[-1][0]

    def getMin(self):
        return self.stack[-1][1]
