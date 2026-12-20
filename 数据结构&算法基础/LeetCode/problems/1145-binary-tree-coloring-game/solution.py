class Solution:
    def btreeGameWinningMove(self, root, n, x):
        def size(p):
            if not p:
                return 0
            return 1 + size(p.left) + size(p.right)

        stack = [root]
        while stack:
            node = stack.pop()
            if node.val == x:
                break
            if node.left:
                stack.append(node.left)
            if node.right:
                stack.append(node.right)
        a = size(node.left)
        b = size(node.right)
        return max(a, b, n - 1 - a - b) > n // 2
