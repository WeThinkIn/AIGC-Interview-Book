class Solution:
    def insertIntoBST(self, root, val):
        if not root:
            return TreeNode(val)
        p = root
        while True:
            if val < p.val:
                if not p.left:
                    p.left = TreeNode(val)
                    break
                p = p.left
            else:
                if not p.right:
                    p.right = TreeNode(val)
                    break
                p = p.right
        return root
