class Solution:
    def largestBSTSubtree(self, root):
        if not root:
            return 0
        q = [root]
        for u in q:
            if u.left:
                q.append(u.left)
            if u.right:
                q.append(u.right)
        inf = float("inf")
        empty = (inf, -inf, 0)
        cache = {}
        best = 0
        for u in reversed(q):
            a, b, c = cache.pop(u.left, empty)
            x, y, z = cache.pop(u.right, empty)
            if b < u.val < x:
                size = c + z + 1
                best = max(best, size)
                cache[u] = (min(a, u.val), max(y, u.val), size)
            else:
                cache[u] = (-inf, inf, 0)
        return best
