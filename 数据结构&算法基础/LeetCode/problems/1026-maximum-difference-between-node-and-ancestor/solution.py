class Solution:
    def maxAncestorDiff(self, root):
        stack = [(root, root.val, root.val)]
        ans = 0
        while stack:
            p, lo, hi = stack.pop()
            lo = min(lo, p.val)
            hi = max(hi, p.val)
            ans = max(ans, hi - lo)
            if p.left:
                stack.append((p.left, lo, hi))
            if p.right:
                stack.append((p.right, lo, hi))
        return ans
