class Solution:
    def longestCycle(self, edges):
        stamp = [0] * len(edges)
        time = 1
        best = -1
        for x in range(len(edges)):
            if stamp[x]:
                continue
            begin = time
            while x != -1 and not stamp[x]:
                stamp[x] = time
                time += 1
                x = edges[x]
            if x != -1 and stamp[x] >= begin:
                best = max(best, time - stamp[x])
        return best
