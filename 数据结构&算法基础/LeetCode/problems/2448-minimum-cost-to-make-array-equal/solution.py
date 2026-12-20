class Solution:
    def minCost(self, nums, cost):
        pairs = sorted(zip(nums, cost))
        need = (sum(cost) + 1) // 2
        for x, w in pairs:
            need -= w
            if need <= 0:
                target = x
                break
        return sum(abs(x - target) * w for x, w in pairs)
