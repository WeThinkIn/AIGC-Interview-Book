class Solution:
    def maxPalindromes(self, s, k):
        n = len(s)
        radius = [0] * (2 * n + 1)
        center = right = 0
        for i in range(2 * n + 1):
            length = min(radius[2 * center - i], right - i) if i < right else 0
            while i - length > 0 and i + length < 2 * n:
                lo = i - length - 1
                hi = i + length + 1
                if lo % 2 and s[lo // 2] != s[hi // 2]:
                    break
                length += 1
            radius[i] = length
            if i + length > right:
                center, right = i, i + length
        last = ans = 0
        for end in range(k, n + 1):
            if (
                end - last >= k
                and radius[2 * end - k] >= k
                or end - last > k
                and radius[2 * end - k - 1] > k
            ):
                ans += 1
                last = end
        return ans
