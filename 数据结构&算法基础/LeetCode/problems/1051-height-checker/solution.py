class Solution:
    def heightChecker(self, heights):
        counts = [0] * 101
        for x in heights:
            counts[x] += 1
        wrong = 0
        v = 1
        for x in heights:
            while not counts[v]:
                v += 1
            wrong += x != v
            counts[v] -= 1
        return wrong
