class Solution:
    def upsideDownBinaryTree(self, root):
        parent = sibling = None
        while root:
            left = root.left
            root.left = sibling
            sibling = root.right
            root.right = parent
            parent = root
            root = left
        return parent
