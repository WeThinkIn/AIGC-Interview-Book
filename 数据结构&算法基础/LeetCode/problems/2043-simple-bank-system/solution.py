class Bank:
    def __init__(self, balance):
        self.a = [0] + balance

    def transfer(self, account1, account2, money):
        if not 1 <= account2 < len(self.a) or not self.withdraw(account1, money):
            return False
        self.a[account2] += money
        return True

    def deposit(self, account, money):
        if not 1 <= account < len(self.a):
            return False
        self.a[account] += money
        return True

    def withdraw(self, account, money):
        if not 1 <= account < len(self.a) or self.a[account] < money:
            return False
        self.a[account] -= money
        return True
