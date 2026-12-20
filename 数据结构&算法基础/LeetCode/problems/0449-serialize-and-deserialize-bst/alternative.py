class Codec:
    def serialize(self, root):
        right = []
        values = []
        while root or right:
            if not root:
                root = right.pop()
            values.append(str(root.val))
            if root.right:
                right.append(root.right)
            root = root.left
        return " ".join(values)

    def deserialize(self, data):
        if not data:
            return None
        nodes = [TreeNode(int(v)) for v in data.split()]
        path = []
        for node in nodes:
            if path:
                if node.val < path[-1].val:
                    path[-1].left = node
                else:
                    parent = path.pop()
                    while path and path[-1].val < node.val:
                        parent = path.pop()
                    parent.right = node
            path.append(node)
        return nodes[0]
