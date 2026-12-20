class Solution:
    def minMoves(self, nums, limit):
        diff = [0] * (2 * limit + 2)
        for i in range(len(nums) // 2):
            a, b = nums[i], nums[-1 - i]
            if a > b:
                a, b = b, a
            diff[a + 1] -= 1
            diff[b + limit + 1] += 1
            diff[a + b] -= 1
            diff[a + b + 1] += 1
        cost = best = len(nums)
        for s in range(2, 2 * limit + 1):
            cost += diff[s]
            if cost < best:
                best = cost
        return best
