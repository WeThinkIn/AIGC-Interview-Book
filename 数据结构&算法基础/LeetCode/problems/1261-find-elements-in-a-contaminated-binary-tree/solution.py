class FindElements:
    def __init__(self, root):
        self.values = set()
        stack = [(root, 0)]
        while stack:
            node, x = stack.pop()
            node.val = x
            self.values.add(x)
            if node.left:
                stack.append((node.left, 2 * x + 1))
            if node.right:
                stack.append((node.right, 2 * x + 2))

    def find(self, target):
        return target in self.values
