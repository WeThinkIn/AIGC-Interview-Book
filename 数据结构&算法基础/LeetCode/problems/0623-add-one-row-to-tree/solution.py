class Solution:
    def addOneRow(self, root, val, depth):
        if depth == 1:
            return TreeNode(val, root, None)
        level = [root]
        for _ in range(depth - 2):
            level = [q for p in level for q in (p.left, p.right) if q]
        for p in level:
            p.left = TreeNode(val, p.left, None)
            p.right = TreeNode(val, None, p.right)
        return root
