class Solution:
    def averageOfSubtree(self, root):
        stack = [(root, False)]
        results = []
        ans = 0
        while stack:
            node, visited = stack.pop()
            if not node:
                results.append((0, 0))
            elif visited:
                b, y = results.pop()
                a, x = results.pop()
                total = a + b + node.val
                size = x + y + 1
                ans += total // size == node.val
                results.append((total, size))
            else:
                stack.append((node, True))
                stack.append((node.right, False))
                stack.append((node.left, False))
        return ans
