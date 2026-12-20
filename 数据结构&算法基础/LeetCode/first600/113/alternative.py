class Solution:
    def pathSum(self, root, targetSum):
        if not root:
            return []
        out = []
        path = []
        stack = [(root, targetSum, 0)]
        while stack:
            node, left, depth = stack.pop()
            del path[depth:]
            path.append(node.val)
            remaining = left - node.val
            if not node.left and not node.right:
                if not remaining:
                    out.append(path.copy())
            else:
                if node.right:
                    stack.append((node.right, remaining, depth + 1))
                if node.left:
                    stack.append((node.left, remaining, depth + 1))
        return out
