class Codec:
    def encode(self, root):
        if root is None:
            return None
        out = TreeNode(root.val)
        stack = [(root, out)]
        while stack:
            src, dst = stack.pop()
            prev = None
            for child in src.children or ():
                node = TreeNode(child.val)
                if prev is None:
                    dst.left = node
                else:
                    prev.right = node
                prev = node
                stack.append((child, node))
        return out

    def decode(self, data):
        if data is None:
            return None
        root = Node(data.val, [])
        stack = [(data, root)]
        while stack:
            src, dst = stack.pop()
            child = src.left
            while child:
                node = Node(child.val, [])
                dst.children.append(node)
                stack.append((child, node))
                child = child.right
        return root
