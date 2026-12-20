class Solution:
    def decodeAtIndex(self, s, k):
        size = 0
        for i, c in enumerate(s):
            if c.isdigit():
                size *= int(c)
            else:
                size += 1
            if size >= k:
                break
        for j in range(i, -1, -1):
            c = s[j]
            if c.isdigit():
                size //= int(c)
                k = (k - 1) % size + 1
            elif k == size:
                return c
            else:
                size -= 1
