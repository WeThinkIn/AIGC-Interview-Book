class Solution:
    def printTree(self, root):
        levels = []
        row = [(root, 0)]
        while row:
            levels.append(row)
            nxt = []
            for node, path in row:
                if node.left:
                    nxt.append((node.left, 2 * path))
                if node.right:
                    nxt.append((node.right, 2 * path + 1))
            row = nxt
        height = len(levels)
        answer = [[""] * ((1 << height) - 1) for _ in levels]
        for depth, row in enumerate(levels):
            for node, path in row:
                column = ((2 * path + 1) << (height - depth - 1)) - 1
                answer[depth][column] = str(node.val)
        return answer
