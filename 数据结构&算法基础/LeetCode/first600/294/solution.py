class Solution:
    def canWin(self, currentState):
        runs = [len(x) for x in currentState.split("-") if x]
        g = [0] * (max(runs, default=0) + 1)
        for size in range(2, len(g)):
            nxt = {g[i] ^ g[size - 2 - i] for i in range(size - 1)}
            while g[size] in nxt:
                g[size] += 1
        v = 0
        for size in runs:
            v ^= g[size]
        return v != 0
