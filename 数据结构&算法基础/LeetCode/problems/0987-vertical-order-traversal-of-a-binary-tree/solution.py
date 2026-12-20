from collections import defaultdict


class Solution:
    def verticalTraversal(self, root):
        cols = defaultdict(list)
        stack = [(root, 0, 0)]
        while stack:
            p, x, y = stack.pop()
            cols[x].append((y, p.val))
            if p.left:
                stack.append((p.left, x - 1, y + 1))
            if p.right:
                stack.append((p.right, x + 1, y + 1))
        return [[v for _, v in sorted(cols[x])] for x in sorted(cols)]
