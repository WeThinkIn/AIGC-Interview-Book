class Solution:
    def countLocalMaximums(self, matrix):
        h, w = len(matrix), len(matrix[0])
        size = 1 << (h - 1).bit_length()
        tree = [0] * (size * 2)
        groups = [[] for _ in range(201)]
        for i, row in enumerate(matrix):
            for j, x in enumerate(row):
                if x:
                    groups[x].append((i, j))

        def any_columns(lo, hi):
            lo = max(0, lo) + size
            hi = min(h, hi) + size
            mask = 0
            while lo < hi:
                if lo & 1:
                    mask |= tree[lo]
                    lo += 1
                if hi & 1:
                    hi -= 1
                    mask |= tree[hi]
                lo >>= 1
                hi >>= 1
            return mask

        total = 0
        for x in range(200, 0, -1):
            for i, j in groups[x]:
                mask = (1 << (j + x + 1)) - (1 << max(0, j - x))
                if any_columns(i - x + 1, i + x) & mask:
                    continue
                inner = (1 << (j + x)) - (1 << max(0, j - x + 1))
                if i >= x and tree[size + i - x] & inner:
                    continue
                if i + x < h and tree[size + i + x] & inner:
                    continue
                total += 1
            for i, j in groups[x]:
                p = size + i
                bit = 1 << j
                while p and not tree[p] & bit:
                    tree[p] |= bit
                    p >>= 1
        return total
