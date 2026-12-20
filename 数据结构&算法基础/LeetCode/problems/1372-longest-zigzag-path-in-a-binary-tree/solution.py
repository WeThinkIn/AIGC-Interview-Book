class Solution:
    def longestZigZag(self, root):
        todo = [(root, 0, 0)]
        best = 0
        while todo:
            p, left, right = todo.pop()
            best = max(best, left, right)
            if p.left:
                todo.append((p.left, right + 1, 0))
            if p.right:
                todo.append((p.right, 0, left + 1))
        return best
