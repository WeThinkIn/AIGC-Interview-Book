class StockSpanner:
    def __init__(self):
        self.stack = []

    def next(self, price):
        size = 1
        while self.stack and self.stack[-1][0] <= price:
            size += self.stack.pop()[1]
        self.stack.append((price, size))
        return size
