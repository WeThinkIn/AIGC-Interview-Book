class Codec:
    def serialize(self, root):
        if not root:
            return ""
        stack = [root]
        data = []
        while stack:
            node = stack.pop()
            data.append(str(node.val))
            if node.right:
                stack.append(node.right)
            if node.left:
                stack.append(node.left)
        return ",".join(data)

    def deserialize(self, data):
        if not data:
            return None
        values = map(int, data.split(","))
        root = TreeNode(next(values))
        path = [root]
        for value in values:
            child = TreeNode(value)
            if value < path[-1].val:
                path[-1].left = child
            else:
                while path and path[-1].val < value:
                    parent = path.pop()
                parent.right = child
            path.append(child)
        return root
