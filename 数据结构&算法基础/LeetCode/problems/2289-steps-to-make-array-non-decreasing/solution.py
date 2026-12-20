class Solution:
    def totalSteps(self, nums):
        stack = []
        ans = 0
        for x in nums:
            rounds = 0
            while stack and stack[-1][0] <= x:
                rounds = max(rounds, stack.pop()[1])
            if stack:
                rounds += 1
                ans = max(ans, rounds)
            else:
                rounds = 0
            stack.append((x, rounds))
        return ans
