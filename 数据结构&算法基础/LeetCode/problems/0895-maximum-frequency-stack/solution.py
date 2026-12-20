from collections import defaultdict


class FreqStack:
    def __init__(self):
        self.freq = defaultdict(int)
        self.levels = [[]]

    def push(self, val):
        self.freq[val] += 1
        f = self.freq[val]
        if f == len(self.levels):
            self.levels.append([])
        self.levels[f].append(val)

    def pop(self):
        x = self.levels[-1].pop()
        if not self.levels[-1]:
            self.levels.pop()
        self.freq[x] -= 1
        if not self.freq[x]:
            del self.freq[x]
        return x
