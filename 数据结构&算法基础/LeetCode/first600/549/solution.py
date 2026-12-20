class Solution:
    def longestConsecutive(self, root):
        if root is None:
            return 0
        stack = [(root, False)]
        length = {}
        best = 1
        while stack:
            node, done = stack.pop()
            if not done:
                stack.append((node, True))
                for c in (node.left, node.right):
                    if c:
                        stack.append((c, False))
                continue
            up = down = 1
            for c in (node.left, node.right):
                if not c:
                    continue
                a, b = length.pop(id(c))
                if c.val == node.val + 1:
                    up = max(up, a + 1)
                if c.val == node.val - 1:
                    down = max(down, b + 1)
            length[id(node)] = (up, down)
            best = max(best, up + down - 1)
        return best
