from heapq import heappush, heappop


class Solution:
    def magicTower(self, nums):
        if sum(nums) < 0:
            return -1
        life = 1
        heap = []
        ans = 0
        for v in nums:
            life += v
            if v < 0:
                heappush(heap, v)
            if life <= 0:
                life -= heappop(heap)
                ans += 1
        return ans
