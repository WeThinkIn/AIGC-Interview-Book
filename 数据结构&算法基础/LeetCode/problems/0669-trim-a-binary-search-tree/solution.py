class Solution:
    def trimBST(self, root, low, high):
        while root and not low <= root.val <= high:
            root = root.right if root.val < low else root.left
        p = root
        while p:
            while p.left and p.left.val < low:
                p.left = p.left.right
            p = p.left
        p = root
        while p:
            while p.right and p.right.val > high:
                p.right = p.right.left
            p = p.right
        return root
