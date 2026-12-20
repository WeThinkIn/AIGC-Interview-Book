class Solution:
    def lowestCommonAncestor(self, root, p, q):
        path = []
        last = None
        node = root
        common = 0
        while node or path:
            if node:
                if node is p or node is q:
                    if common:
                        return path[common - 1]
                    common = len(path) + 1
                path.append(node)
                node = node.left
            else:
                right = path[-1].right
                if right and right is not last:
                    node = right
                else:
                    last = path.pop()
                    if len(path) < common:
                        common = len(path)
