class Solution:
    def lenLongestFibSubseq(self, arr):
        present = set(arr)
        best = 0
        for i, a in enumerate(arr):
            for j in range(i + 1, len(arr)):
                b = arr[j]
                if b - a < a and b - a in present:
                    continue
                x, y, length = a, b, 2
                while x + y in present:
                    x, y = y, x + y
                    length += 1
                if length > best:
                    best = length
        return best if best >= 3 else 0
