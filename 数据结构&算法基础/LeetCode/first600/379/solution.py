class PhoneDirectory:
    def __init__(self, maxNumbers):
        self.free = list(range(maxNumbers - 1, -1, -1))
        self.used = bytearray(maxNumbers)

    def get(self):
        if not self.free:
            return -1
        x = self.free.pop()
        self.used[x] = 1
        return x

    def check(self, number):
        return not self.used[number]

    def release(self, number):
        if self.used[number]:
            self.used[number] = 0
            self.free.append(number)
