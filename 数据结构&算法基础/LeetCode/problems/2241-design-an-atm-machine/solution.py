class ATM:
    def __init__(self):
        self.bills = [0] * 5
        self.values = (20, 50, 100, 200, 500)

    def deposit(self, banknotesCount):
        for i, x in enumerate(banknotesCount):
            self.bills[i] += x

    def withdraw(self, amount):
        use = [0] * 5
        for i in range(4, -1, -1):
            take = min(self.bills[i], amount // self.values[i])
            use[i] = take
            amount -= take * self.values[i]
        if amount:
            return [-1]
        for i, x in enumerate(use):
            self.bills[i] -= x
        return use
