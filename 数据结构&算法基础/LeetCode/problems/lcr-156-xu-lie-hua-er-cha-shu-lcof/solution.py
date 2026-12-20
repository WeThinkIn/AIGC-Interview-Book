from collections import deque


class Codec:
    def serialize(self, root):
        values = []
        queue = deque([root])
        while queue:
            node = queue.popleft()
            if node is None:
                values.append("#")
            else:
                values.append(str(node.val))
                queue.extend((node.left, node.right))
        while values and values[-1] == "#":
            values.pop()
        return ",".join(values)

    def deserialize(self, data):
        if not data:
            return None
        values = iter(data.split(","))
        root = TreeNode(int(next(values)))
        queue = deque([root])
        while queue:
            node = queue.popleft()
            for side in ("left", "right"):
                value = next(values, "#")
                if value != "#":
                    child = TreeNode(int(value))
                    setattr(node, side, child)
                    queue.append(child)
        return root
