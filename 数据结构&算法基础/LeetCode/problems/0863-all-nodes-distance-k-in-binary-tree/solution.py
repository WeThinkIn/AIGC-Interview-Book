class Solution:
    def distanceK(self, root, target, k):
        parent = {root: None}
        stack = [root]
        while stack:
            x = stack.pop()
            for y in (x.left, x.right):
                if y:
                    stack.append(y)
                    parent[y] = x
        layer = [(target, None)]
        for _ in range(k):
            if not layer:
                return []
            layer = [
                (y, x)
                for x, prev in layer
                for y in (x.left, x.right, parent[x])
                if y and y is not prev
            ]
        return [x.val for x, _ in layer]
