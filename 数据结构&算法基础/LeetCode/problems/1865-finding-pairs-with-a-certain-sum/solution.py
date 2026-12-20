from collections import Counter


class FindSumPairs:
    def __init__(self, nums1, nums2):
        self.a = tuple(Counter(nums1).items())
        self.b = nums2.copy()
        self.counts = Counter(nums2)

    def add(self, index, val):
        x = self.b[index]
        self.counts[x] -= 1
        if not self.counts[x]:
            del self.counts[x]
        self.b[index] = x + val
        self.counts[x + val] += 1

    def count(self, tot):
        return sum(c * self.counts.get(tot - x, 0) for x, c in self.a if x < tot)
