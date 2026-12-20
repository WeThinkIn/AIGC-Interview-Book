class Solution:
    def getNumber(self, root, ops):
        stack = []
        index = {}
        node = root
        while node or stack:
            while node:
                stack.append(node)
                node = node.left
            node = stack.pop()
            index[node.val] = len(index)
            node = node.right
        parent = list(range(len(index) + 1))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        red = 0
        for color, x, y in reversed(ops):
            i, end = find(index[x]), index[y]
            while i <= end:
                red += color
                parent[i] = find(i + 1)
                i = parent[i]
        return red
