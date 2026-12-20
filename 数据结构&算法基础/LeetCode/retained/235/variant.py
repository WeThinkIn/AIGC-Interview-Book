class Solution:
    def lowestCommonAncestor(self, root, p, q):
        a, b = p.val, q.val
        while True:
            x = root.val
            if a < x and b < x:
                root = root.left
            elif a > x and b > x:
                root = root.right
            else:
                return root
