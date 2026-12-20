class CustomStack:
    def __init__(self, maxSize):
        self.capacity = maxSize
        self.values = []
        self.bonus = []

    def push(self, x):
        if len(self.values) < self.capacity:
            self.values.append(x)
            self.bonus.append(0)

    def pop(self):
        if not self.values:
            return -1
        change = self.bonus.pop()
        if self.bonus:
            self.bonus[-1] += change
        return self.values.pop() + change

    def increment(self, k, val):
        p = min(k, len(self.bonus))
        if p:
            self.bonus[p - 1] += val
