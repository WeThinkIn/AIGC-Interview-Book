class Solution:
    def canTransform(self, start, result):
        i = j = 0
        n = len(start)
        while True:
            while i < n and start[i] == "X":
                i += 1
            while j < n and result[j] == "X":
                j += 1
            if i == n or j == n:
                return i == j
            c = start[i]
            if c != result[j] or (c == "L" and j > i) or (c == "R" and j < i):
                return False
            i += 1
            j += 1
