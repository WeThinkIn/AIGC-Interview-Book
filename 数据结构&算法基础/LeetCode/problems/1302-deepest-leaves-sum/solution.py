class Solution:
    def deepestLeavesSum(self, root):
        layer = [root] if root else []
        while layer:
            children = [c for v in layer for c in (v.left, v.right) if c]
            if not children:
                return sum(v.val for v in layer)
            layer = children
        return 0
