class Solution:
    def treeToDoublyList(self, root):
        if not root:
            return None
        stack = []
        prev = first = None
        while stack or root:
            while root:
                stack.append(root)
                root = root.left
            node = stack.pop()
            if prev:
                prev.right = node
                node.left = prev
            else:
                first = node
            prev = node
            root = node.right
        first.left = prev
        prev.right = first
        return first
