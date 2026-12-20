from collections import Counter


class Solution:
    def minimumTotalCost(self, nums1, nums2):
        same = Counter()
        cost = count = 0
        for i, (x, y) in enumerate(zip(nums1, nums2)):
            if x == y:
                same[x] += 1
                count += 1
                cost += i
        if not count:
            return 0
        dominant, freq = same.most_common(1)[0]
        need = 2 * freq - count
        if need <= 0:
            return cost
        for i, (x, y) in enumerate(zip(nums1, nums2)):
            if x != y and x != dominant and y != dominant:
                cost += i
                need -= 1
                if not need:
                    return cost
        return -1
