class Solution:
    def widthOfBinaryTree(self, root):
        level = [(root, 0)]
        best = 1
        while level:
            offset = level[0][1]
            best = max(best, level[-1][1] - offset + 1)
            nxt = []
            for p, i in level:
                j = (i - offset) * 2
                if p.left:
                    nxt.append((p.left, j))
                if p.right:
                    nxt.append((p.right, j + 1))
            level = nxt
        return best
