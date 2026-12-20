class Solution:
    def findTilt(self, root):
        if not root:
            return 0
        todo = [(root, False)]
        sums = {}
        tilt = 0
        while todo:
            node, seen = todo.pop()
            if seen:
                a = sums.pop(node.left, 0)
                b = sums.pop(node.right, 0)
                tilt += abs(a - b)
                sums[node] = node.val + a + b
            else:
                todo.append((node, True))
                if node.left:
                    todo.append((node.left, False))
                if node.right:
                    todo.append((node.right, False))
        return tilt
