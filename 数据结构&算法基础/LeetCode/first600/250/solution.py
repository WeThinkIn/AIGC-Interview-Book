class Solution:
    def countUnivalSubtrees(self, root):
        if not root:
            return 0
        q = [root]
        for u in q:
            if u.left:
                q.append(u.left)
            if u.right:
                q.append(u.right)
        same = set()
        ans = 0
        for u in reversed(q):
            if all(not v or (v in same and v.val == u.val) for v in (u.left, u.right)):
                same.add(u)
                ans += 1
        return ans
