from collections import defaultdict


class Solution:
    def verticalOrder(self, root):
        if not root:
            return []
        cols = defaultdict(list)
        q = [(root, 0)]
        for p, x in q:
            cols[x].append(p.val)
            if p.left:
                q.append((p.left, x - 1))
            if p.right:
                q.append((p.right, x + 1))
        return [cols[i] for i in range(min(cols), max(cols) + 1)]
