class Solution:
    def xorOperation(self, n, start):
        def prefix(x):
            return (x, 1, x + 1, 0)[x % 4]

        first = start >> 1
        high = prefix(first + n - 1) ^ prefix(first - 1)
        return (high << 1) | (start & n & 1)
