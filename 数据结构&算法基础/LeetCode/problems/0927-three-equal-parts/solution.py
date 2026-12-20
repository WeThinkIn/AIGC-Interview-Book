class Solution:
    def threeEqualParts(self, arr):
        ones = sum(arr)
        if not ones:
            return [0, 2]
        q, rem = divmod(ones, 3)
        if rem:
            return [-1, -1]
        seen = 0
        for i, x in enumerate(arr):
            if x:
                if seen == 0:
                    a = i
                if seen == q:
                    b = i
                if seen == 2 * q:
                    c = i
                    break
                seen += 1
        n = len(arr)
        width = n - c
        if a + width > b or b + width > c:
            return [-1, -1]
        while c < n:
            if arr[a] != arr[b] or arr[b] != arr[c]:
                return [-1, -1]
            a += 1
            b += 1
            c += 1
        return [a - 1, b]
