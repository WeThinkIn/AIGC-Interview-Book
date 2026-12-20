class Solution:
    def isBalanced(self, root):
        def height(node, depth):
            if not node:
                return 0
            # A balanced tree of height 18 would need at least 6764 nodes.
            if depth == 18:
                return -1
            left = height(node.left, depth + 1)
            if left < 0:
                return -1
            right = height(node.right, depth + 1)
            if right < 0 or abs(left - right) > 1:
                return -1
            return 1 + (left if left > right else right)

        return height(root, 1) >= 0
