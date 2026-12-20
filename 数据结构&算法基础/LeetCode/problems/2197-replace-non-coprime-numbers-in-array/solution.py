from math import gcd


class Solution:
    def replaceNonCoprimes(self, nums):
        stack = []
        for x in nums:
            while stack:
                g = gcd(stack[-1], x)
                if g == 1:
                    break
                x = x // g * stack.pop()
            stack.append(x)
        return stack
