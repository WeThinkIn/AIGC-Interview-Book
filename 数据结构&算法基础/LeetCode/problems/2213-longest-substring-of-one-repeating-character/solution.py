class Solution:
    def longestRepeating(self, s, queryCharacters, queryIndices):
        n = len(s)
        size = 1 << (n - 1).bit_length()
        tree = [None] * (size * 2)

        def join(a, b):
            if a is None:
                return b
            if b is None:
                return a
            x, al, ar, ap, asuf, am = a
            y, bl, br, bp, bsuf, bm = b
            best = max(am, bm)
            if ar == bl:
                best = max(best, asuf + bp)
                if ap == x:
                    ap += bp
                if bsuf == y:
                    bsuf += asuf
            return x + y, al, br, ap, bsuf, best

        for i, c in enumerate(s, size):
            tree[i] = (1, c, c, 1, 1, 1)
        for i in range(size - 1, 0, -1):
            tree[i] = join(tree[i * 2], tree[i * 2 + 1])
        ans = []
        for i, c in zip(queryIndices, queryCharacters):
            p = size + i
            if tree[p][1] != c:
                tree[p] = (1, c, c, 1, 1, 1)
                p >>= 1
                while p:
                    value = join(tree[2 * p], tree[2 * p + 1])
                    if tree[p] == value:
                        break
                    tree[p] = value
                    p >>= 1
            ans.append(tree[1][-1])
        return ans
