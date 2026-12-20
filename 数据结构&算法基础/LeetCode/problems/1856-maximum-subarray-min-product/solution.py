class Solution:
    def maxSumMinProduct(self, nums):
        stack = []
        best = total = 0
        for x in nums:
            start = total
            while stack and stack[-1][0] >= x:
                v, start = stack.pop()
                best = max(best, v * (total - start))
            stack.append((x, start))
            total += x
        for v, start in stack:
            best = max(best, v * (total - start))
        return best % 1000000007
