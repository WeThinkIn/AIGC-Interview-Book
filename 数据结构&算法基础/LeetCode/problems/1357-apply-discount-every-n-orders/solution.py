class Cashier:
    def __init__(self, n, discount, products, prices):
        self.price = dict(zip(products, prices))
        self.n = n
        self.rate = 100 - discount
        self.count = 0

    def getBill(self, product, amount):
        self.count += 1
        total = sum(self.price[x] * a for x, a in zip(product, amount))
        return total * self.rate / 100 if self.count % self.n == 0 else total
