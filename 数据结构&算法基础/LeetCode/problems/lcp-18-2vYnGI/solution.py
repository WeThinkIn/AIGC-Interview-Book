from itertools import accumulate


class Solution:
    def breakfastNumber(self, staple, drinks, x):
        counts = [0] * (x + 1)
        for p in drinks:
            if p <= x:
                counts[p] += 1
        prefix = list(accumulate(counts))
        return sum(prefix[x - p] for p in staple if p <= x) % 1000000007
