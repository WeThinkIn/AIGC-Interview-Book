from itertools import accumulate


class Solution:
    def totalStrength(self, strength):
        n = len(strength)
        mod = 1000000007
        p = list(accumulate(accumulate(strength, initial=0), initial=0))
        stack = [-1]
        ans = 0
        for right in range(n + 1):
            while len(stack) > 1 and (
                right == n or strength[stack[-1]] >= strength[right]
            ):
                mid = stack.pop()
                left = stack[-1]
                tail = (p[right + 1] - p[mid + 1]) * (mid - left)
                head = (p[mid + 1] - p[left + 1]) * (right - mid)
                ans = (ans + strength[mid] * (tail - head)) % mod
            stack.append(right)
        return ans
