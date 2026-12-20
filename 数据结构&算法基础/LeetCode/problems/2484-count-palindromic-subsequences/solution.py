class Solution:
    def countPalindromes(self, s):
        left = [0] * 10
        right = [0] * 10
        pairs = [[0] * 10 for _ in range(10)]
        reverse = [[0] * 10 for _ in range(10)]
        for c in reversed(s):
            x = ord(c) - 48
            for y in range(10):
                reverse[x][y] += right[y]
            right[x] += 1
        total = matched = 0
        for c in s:
            x = ord(c) - 48
            right[x] -= 1
            row = reverse[x]
            col = pairs[x]
            for y in range(10):
                row[y] -= right[y]
                matched -= col[y] * right[y]
            total += matched
            for y in range(10):
                col[y] += left[y]
                matched += left[y] * row[y]
            left[x] += 1
        return total % 1000000007
