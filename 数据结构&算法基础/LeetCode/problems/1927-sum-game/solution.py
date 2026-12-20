class Solution:
    def sumGame(self, num):
        diff = 0
        half = len(num) // 2
        for i, c in enumerate(num):
            value = 9 if c == "?" else int(c) * 2
            diff += value if i < half else -value
        return diff != 0
