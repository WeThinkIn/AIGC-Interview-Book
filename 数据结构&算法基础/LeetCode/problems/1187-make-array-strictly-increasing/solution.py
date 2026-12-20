from bisect import bisect_right


class Solution:
    def makeArrayIncreasing(self, arr1, arr2):
        pool = sorted(set(arr2))
        states = {-1: 0}
        for x in arr1:
            nxt = {}
            best = len(arr1) + 1
            for last, cost in states.items():
                if last < x and cost < best:
                    best = cost
                i = bisect_right(pool, last)
                if i < len(pool):
                    y = pool[i]
                    if cost + 1 < nxt.get(y, len(arr1) + 1):
                        nxt[y] = cost + 1
            if best <= len(arr1):
                nxt[x] = min(best, nxt.get(x, best))
            if not nxt:
                return -1
            states = {}
            low = len(arr1) + 1
            for value in sorted(nxt):
                if nxt[value] < low:
                    low = nxt[value]
                    states[value] = low
        return min(states.values())
