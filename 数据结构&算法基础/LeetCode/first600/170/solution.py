class TwoSum:
    def __init__(self):
        self.count = {}

    def add(self, number):
        self.count[number] = self.count.get(number, 0) + 1

    def find(self, value):
        for x in self.count:
            y = value - x
            if self.count.get(y, 0) > (x == y):
                return True
        return False
