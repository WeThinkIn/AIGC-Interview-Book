from collections import Counter
from math import isqrt


class Solution:
    def numberOfPairs(self, nums1, nums2, queries):
        n = len(nums2)
        width = max(1, 2 * isqrt(n))
        blocks = [nums2[i : i + width] for i in range(0, n, width)]
        offset = [0] * len(blocks)
        freq = [dict(Counter(block)) for block in blocks]
        first = list(Counter(nums1).items())
        answer = []
        for op in queries:
            if op[0] == 1:
                _, x, y, add = op
                for b in range(x // width, y // width + 1):
                    row = blocks[b]
                    start = b * width
                    l = max(0, x - start)
                    r = min(len(row), y - start + 1)
                    if l == 0 and r == len(row):
                        offset[b] += add
                    else:
                        row[l:r] = [v + add for v in row[l:r]]
                        freq[b] = dict(Counter(row))
            else:
                total = 0
                for delta, hist in zip(offset, freq):
                    goal = op[1] - delta
                    for x, count in first:
                        total += hist.get(goal - x, 0) * count
                answer.append(total)
        return answer
