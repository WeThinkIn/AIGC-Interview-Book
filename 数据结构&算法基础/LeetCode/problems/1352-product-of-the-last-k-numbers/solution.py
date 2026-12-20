class ProductOfNumbers:
    def __init__(self):
        self.p = [1]

    def add(self, num):
        if num:
            self.p.append(self.p[-1] * num)
        else:
            self.p = [1]

    def getProduct(self, k):
        if k >= len(self.p):
            return 0
        return self.p[-1] // self.p[-1 - k]
