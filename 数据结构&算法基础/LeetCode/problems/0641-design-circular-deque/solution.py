class MyCircularDeque:
    def __init__(self, k):
        self.data = [0] * k
        self.i = self.size = 0

    def insertFront(self, value):
        if self.isFull():
            return False
        self.i = (self.i - 1) % len(self.data)
        self.data[self.i] = value
        self.size += 1
        return True

    def insertLast(self, value):
        if self.isFull():
            return False
        self.data[(self.i + self.size) % len(self.data)] = value
        self.size += 1
        return True

    def deleteFront(self):
        if not self.size:
            return False
        self.i = (self.i + 1) % len(self.data)
        self.size -= 1
        return True

    def deleteLast(self):
        if not self.size:
            return False
        self.size -= 1
        return True

    def getFront(self):
        return self.data[self.i] if self.size else -1

    def getRear(self):
        return self.data[(self.i + self.size - 1) % len(self.data)] if self.size else -1

    def isEmpty(self):
        return self.size == 0

    def isFull(self):
        return self.size == len(self.data)
