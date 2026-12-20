class LUPrefix:
    def __init__(self, n):
        self.data = bytearray(n + 2)
        self.next = 1

    def upload(self, video):
        self.data[video] = 1

    def longest(self):
        while self.data[self.next]:
            self.next += 1
        return self.next - 1
