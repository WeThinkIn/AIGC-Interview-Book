class Solution:
    def treeToDoublyList(self, root):
        if root is None:
            return None
        stack = []
        head = prev = None
        while root or stack:
            while root:
                stack.append(root)
                root = root.left
            node = stack.pop()
            if prev:
                prev.right = node
                node.left = prev
            else:
                head = node
            prev = node
            root = node.right
        prev.right = head
        head.left = prev
        return head
