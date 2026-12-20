class Solution:
    def pseudoPalindromicPaths(self, root):
        total = 0
        stack = [(root, 0)]
        while stack:
            node, bits = stack.pop()
            bits ^= 1 << node.val
            if node.left:
                stack.append((node.left, bits))
            if node.right:
                stack.append((node.right, bits))
            if not node.left and not node.right and bits & (bits - 1) == 0:
                total += 1
        return total
