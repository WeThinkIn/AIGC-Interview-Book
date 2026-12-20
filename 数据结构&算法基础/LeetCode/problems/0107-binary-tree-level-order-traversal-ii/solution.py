class Solution:
    def levelOrderBottom(self, root):
        if not root:
            return []
        ans, layer = [], [root]
        while layer:
            ans.append([p.val for p in layer])
            layer = [q for p in layer for q in (p.left, p.right) if q]
        ans.reverse()
        return ans
