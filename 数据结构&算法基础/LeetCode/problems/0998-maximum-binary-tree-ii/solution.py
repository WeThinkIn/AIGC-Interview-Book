class Solution:
    def insertIntoMaxTree(self, root, val):
        p = TreeNode(val)
        if val > root.val:
            p.left = root
            return p
        q = root
        while q.right and q.right.val > val:
            q = q.right
        p.left = q.right
        q.right = p
        return root
