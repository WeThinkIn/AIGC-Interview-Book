class Solution:
    def canChange(self, start, target):
        i = 0
        n = len(start)
        for j, ch in enumerate(target):
            if ch == "_":
                continue
            while i < n and start[i] == "_":
                i += 1
            if i == n or start[i] != ch:
                return False
            if ch == "L" and i < j or ch == "R" and i > j:
                return False
            i += 1
        while i < n and start[i] == "_":
            i += 1
        return i == n
