from collections import deque


class CBTInserter:
    def __init__(self, root):
        self.root = root
        self.parents = deque([root])
        while self.parents[0].right:
            x = self.parents.popleft()
            self.parents.extend((x.left, x.right))
        if self.parents[0].left:
            self.parents.append(self.parents[0].left)

    def insert(self, v):
        parent = self.parents[0]
        child = TreeNode(v)
        if parent.left is None:
            parent.left = child
        else:
            parent.right = child
            self.parents.popleft()
        self.parents.append(child)
        return parent.val

    def get_root(self):
        return self.root
