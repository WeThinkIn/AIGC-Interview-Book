class Solution:
    def recoverFromPreorder(self, traversal):
        path = []
        i = 0
        while i < len(traversal):
            d = 0
            while traversal[i] == "-":
                d += 1
                i += 1
            j = i
            while i < len(traversal) and traversal[i].isdigit():
                i += 1
            node = TreeNode(int(traversal[j:i]))
            del path[d:]
            if path:
                parent = path[-1]
                if not parent.left:
                    parent.left = node
                else:
                    parent.right = node
            path.append(node)
        return path[0]
