class Solution:
    def longestConsecutive(self, root):
        if not root:
            return 0
        best = 1
        q = [(root, 1)]
        while q:
            u, k = q.pop()
            best = max(best, k)
            for v in (u.left, u.right):
                if v:
                    q.append((v, k + 1 if v.val == u.val + 1 else 1))
        return best
