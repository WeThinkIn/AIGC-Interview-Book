class Solution:
    def isCompleteTree(self, root):
        q = [root]
        gap = False
        for node in q:
            if node is None:
                gap = True
            else:
                if gap:
                    return False
                q.append(node.left)
                q.append(node.right)
        return True
