class Solution:
    def findTilt(self, root):
        if not root:
            return 0
        stack = [root]
        for x in stack:
            if x.left:
                stack.append(x.left)
            if x.right:
                stack.append(x.right)
        sums = {}
        ans = 0
        while stack:
            x = stack.pop()
            a = sums.pop(x.left, 0) if x.left else 0
            b = sums.pop(x.right, 0) if x.right else 0
            ans += abs(a - b)
            sums[x] = a + b + x.val
        return ans
