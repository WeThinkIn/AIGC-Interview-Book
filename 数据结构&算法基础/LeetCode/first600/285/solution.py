class Solution:
    def inorderSuccessor(self, root, p):
        best = None
        while root:
            if root.val > p.val:
                best = root
                root = root.left
            else:
                root = root.right
        return best
