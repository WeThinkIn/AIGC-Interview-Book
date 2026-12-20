class Solution:
    def closestValue(self, root, target):
        best = root.val
        while root:
            x = root.val
            if (abs(x - target), x) < (abs(best - target), best):
                best = x
            if x == target:
                break
            root = root.left if x > target else root.right
        return best
