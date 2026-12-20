class MyCircularQueue:
    def __init__(self, k):
        self.data = [0] * k
        self.first = self.size = 0

    def enQueue(self, value):
        if self.isFull():
            return False
        self.data[(self.first + self.size) % len(self.data)] = value
        self.size += 1
        return True

    def deQueue(self):
        if self.isEmpty():
            return False
        self.first = (self.first + 1) % len(self.data)
        self.size -= 1
        return True

    def Front(self):
        return self.data[self.first] if self.size else -1

    def Rear(self):
        return (
            self.data[(self.first + self.size - 1) % len(self.data)]
            if self.size
            else -1
        )

    def isEmpty(self):
        return self.size == 0

    def isFull(self):
        return self.size == len(self.data)
