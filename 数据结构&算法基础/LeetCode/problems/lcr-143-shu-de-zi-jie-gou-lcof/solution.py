class Solution:
    def isSubStructure(self, A, B):
        if not A or not B:
            return False
        todo = [A]
        while todo:
            root = todo.pop()
            if root.val == B.val:
                pairs = [(root, B)]
                while pairs:
                    x, y = pairs.pop()
                    if x is None or x.val != y.val:
                        break
                    if y.left:
                        pairs.append((x.left, y.left))
                    if y.right:
                        pairs.append((x.right, y.right))
                else:
                    return True
            if root.left:
                todo.append(root.left)
            if root.right:
                todo.append(root.right)
        return False
