class Solution:
    def shortestPalindrome(self, s):
        size = len(s)
        if size < 2:
            return s
        text = s + "#" + s[::-1]
        n = len(text)
        z = [0] * n
        left = right = 0
        for i in range(1, n):
            if i < right:
                z[i] = min(right - i, z[i - left])
            while i + z[i] < n and text[z[i]] == text[i + z[i]]:
                z[i] += 1
            if i + z[i] > right:
                left, right = i, i + z[i]
            if i > size and i + z[i] == n:
                return s[z[i] :][::-1] + s
        return s
