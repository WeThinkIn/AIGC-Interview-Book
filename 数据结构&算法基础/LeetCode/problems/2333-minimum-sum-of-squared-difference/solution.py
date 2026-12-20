from collections import Counter


class Solution:
    def minSumSquareDiff(self, nums1, nums2, k1, k2):
        freq = Counter(abs(x - y) for x, y in zip(nums1, nums2))
        k = k1 + k2
        if sum(x * c for x, c in freq.items()) <= k:
            return 0
        levels = sorted(freq, reverse=True)
        levels.append(0)
        count = 0
        for i, x in enumerate(levels):
            count += freq[x]
            cost = (x - levels[i + 1]) * count
            if k < cost:
                q, r = divmod(k, count)
                y = x - q
                return (
                    (count - r) * y * y
                    + r * (y - 1) ** 2
                    + sum(v * v * freq[v] for v in levels[i + 1 :])
                )
            k -= cost
