class Solution:
    def goodNodes(self, root):
        stack = [(root, root.val)]
        total = 0
        while stack:
            x, peak = stack.pop()
            if x.val >= peak:
                total += 1
                peak = x.val
            if x.left:
                stack.append((x.left, peak))
            if x.right:
                stack.append((x.right, peak))
        return total
