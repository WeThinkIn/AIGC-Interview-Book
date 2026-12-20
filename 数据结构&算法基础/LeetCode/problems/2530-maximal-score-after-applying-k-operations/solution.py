from heapq import heapify, heapreplace


class Solution:
    def maxKelements(self, nums, k):
        q = [-v for v in nums]
        heapify(q)
        ans = 0
        for i in range(k):
            if q[0] == -1:
                return ans + k - i
            x = q[0]
            ans -= x
            heapreplace(q, x // 3)
        return ans
