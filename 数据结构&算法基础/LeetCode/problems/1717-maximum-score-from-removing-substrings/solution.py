class Solution:
    def maximumGain(self, s, x, y):
        if x < y:
            x, y = y, x
            first, second = "b", "a"
        else:
            first, second = "a", "b"
        left = right = ans = 0
        for c in s:
            if c == first:
                left += 1
            elif c == second:
                if left:
                    left -= 1
                    ans += x
                else:
                    right += 1
            else:
                ans += min(left, right) * y
                left = right = 0
        return ans + min(left, right) * y
