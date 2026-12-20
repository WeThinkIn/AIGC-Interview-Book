from collections import deque


class Codec:
    def serialize(self, root):
        if root is None:
            return ""
        data = []
        queue = deque([root])
        while queue:
            node = queue.popleft()
            children = node.children or []
            data.extend((str(node.val), str(len(children))))
            queue.extend(children)
        return " ".join(data)

    def deserialize(self, data):
        if not data:
            return None
        tokens = map(int, data.split())
        root = Node(next(tokens), [])
        queue = deque([(root, next(tokens))])
        while queue:
            node, degree = queue.popleft()
            for _ in range(degree):
                child = Node(next(tokens), [])
                node.children.append(child)
                queue.append((child, next(tokens)))
        return root
