class Solution:
    def findSecondMinimumValue(self, root):
        least = root.val
        best = float("inf")
        stack = [root]
        while stack:
            p = stack.pop()
            if p.val > least:
                if p.val < best:
                    best = p.val
            elif p.left:
                stack.append(p.left)
                stack.append(p.right)
        return best if best < float("inf") else -1
