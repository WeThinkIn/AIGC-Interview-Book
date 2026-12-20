class Solution:
    def pathTarget(self, root, target):
        if not root:
            return []
        result, path = [], []
        todo = [(root, target)]
        while todo:
            node, left = todo.pop()
            if node is None:
                path.pop()
                continue
            path.append(node.val)
            left -= node.val
            todo.append((None, 0))
            if not node.left and not node.right and left == 0:
                result.append(path.copy())
            if node.right:
                todo.append((node.right, left))
            if node.left:
                todo.append((node.left, left))
        return result
