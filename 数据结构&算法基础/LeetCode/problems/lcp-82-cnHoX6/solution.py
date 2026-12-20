from collections import Counter
from functools import cache
from math import factorial, comb


class Solution:
    def treeOfInfiniteSouls(self, gem, p, target):
        n = len(gem)
        if p in (1, 2, 5):
            return factorial(n) * comb(2 * n - 2, n - 1) // n if 9 % p == target else 0
        total = (1 << n) - 1
        width = [0] * (total + 1)
        for mask in range(1, total + 1):
            bit = mask & -mask
            width[mask] = width[mask - bit] + len(str(gem[bit.bit_length() - 1])) + 4
        power = [pow(10, i, p) for i in range(width[total] + 1)]
        undo = [pow(10, -i, p) for i in range(width[total] + 1)]

        def parts(mask):
            left = (mask - 1) & mask
            while left:
                yield left, mask ^ left
                left = (left - 1) & mask

        @cache
        def table(mask):
            if mask.bit_count() == 1:
                v = gem[mask.bit_length() - 1]
                return {(power[width[mask] - 3] + 10 * v + 9) % p: 1}
            base = power[width[mask] - 3] + 9
            counts = Counter()
            for left, right in parts(mask):
                shift = power[width[right] - 1]
                right_values = table(right).items()
                for a, first in table(left).items():
                    head = (base + shift * a) % p
                    for b, second in right_values:
                        counts[(head + 10 * b) % p] += first * second
            return counts

        def count(mask, need):
            if mask.bit_count() <= 5:
                return table(mask).get(need, 0)
            remaining = need - power[width[mask] - 3] - 9
            result = 0
            for left, right in parts(mask):
                pos = width[right] - 1
                if left.bit_count() >= right.bit_count():
                    for b, freq in table(right).items():
                        value = (remaining - 10 * b) * undo[pos] % p
                        result += freq * count(left, value)
                else:
                    for a, freq in table(left).items():
                        value = (remaining - power[pos] * a) * undo[1] % p
                        result += freq * count(right, value)
            return result

        return count(total, target)
