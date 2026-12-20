from collections import Counter
from math import comb


class Solution:
    def threeSumMulti(self, arr, target):
        count = Counter(arr)
        values = sorted(count)
        ans = 0
        for i, x in enumerate(values):
            if x * 3 > target:
                break
            for j in range(i, len(values)):
                y = values[j]
                z = target - x - y
                if z < y:
                    break
                if z not in count:
                    continue
                if x == z:
                    ans += comb(count[x], 3)
                elif x == y:
                    ans += comb(count[x], 2) * count[z]
                elif y == z:
                    ans += count[x] * comb(count[y], 2)
                else:
                    ans += count[x] * count[y] * count[z]
        return ans % 1000000007
