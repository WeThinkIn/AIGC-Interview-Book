class Solution:
    def __init__(self):
        self.block = [""] * 4
        self.i = self.size = 0

    def read(self, buf, n):
        wrote = 0
        while wrote < n:
            if self.i == self.size:
                self.size = read4(self.block)
                self.i = 0
                if not self.size:
                    break
            take = min(n - wrote, self.size - self.i)
            buf[wrote : wrote + take] = self.block[self.i : self.i + take]
            self.i += take
            wrote += take
        return wrote
