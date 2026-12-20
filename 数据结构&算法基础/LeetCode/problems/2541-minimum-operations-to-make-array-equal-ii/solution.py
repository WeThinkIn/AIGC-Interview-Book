class Solution:
    def minOperations(self, nums1, nums2, k):
        if not k:
            return 0 if nums1 == nums2 else -1
        balance = cost = 0
        for x, y in zip(nums1, nums2):
            d = x - y
            if d % k:
                return -1
            balance += d
            if d > 0:
                cost += d
        return cost // k if balance == 0 else -1
