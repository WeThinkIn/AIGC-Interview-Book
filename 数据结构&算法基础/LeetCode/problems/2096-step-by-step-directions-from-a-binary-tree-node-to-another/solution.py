class Solution:
    def getDirections(self, root, startValue, destValue):
        parent = {root.val: (None, "")}
        stack = [root]
        while stack and (startValue not in parent or destValue not in parent):
            node = stack.pop()
            if node.left:
                parent[node.left.val] = (node.val, "L")
                stack.append(node.left)
            if node.right:
                parent[node.right.val] = (node.val, "R")
                stack.append(node.right)
        up = {}
        v = startValue
        while v is not None:
            up[v] = len(up)
            v = parent[v][0]
        v = destValue
        down = []
        while v not in up:
            v, d = parent[v]
            down.append(d)
        return "U" * up[v] + "".join(reversed(down))
