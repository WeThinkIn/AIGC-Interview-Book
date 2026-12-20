from bisect import bisect_left


class Solution:
    def minOperations(self, target, arr):
        where = {x: i for i, x in enumerate(target)}
        tails = []
        for x in arr:
            i = where.get(x)
            if i is None:
                continue
            j = bisect_left(tails, i)
            if j == len(tails):
                tails.append(i)
            else:
                tails[j] = i
        return len(target) - len(tails)
