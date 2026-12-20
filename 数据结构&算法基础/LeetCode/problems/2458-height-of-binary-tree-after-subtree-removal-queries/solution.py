class Solution:
    def treeQueries(self, root, queries):
        enter = {}
        leave = {}
        depths = []
        stack = [(root, 0)]
        while stack:
            node, d = stack.pop()
            if d < 0:
                leave[node.val] = len(depths)
                continue
            enter[node.val] = len(depths)
            depths.append(d)
            stack.append((node, -1))
            if node.right:
                stack.append((node.right, d + 1))
            if node.left:
                stack.append((node.left, d + 1))
        n = len(depths)
        prefix = [0] * (n + 1)
        suffix = [0] * (n + 1)
        for i, x in enumerate(depths):
            prefix[i + 1] = max(prefix[i], x)
        for i in range(n - 1, -1, -1):
            suffix[i] = max(suffix[i + 1], depths[i])
        return [max(prefix[enter[x]], suffix[leave[x]]) for x in queries]
