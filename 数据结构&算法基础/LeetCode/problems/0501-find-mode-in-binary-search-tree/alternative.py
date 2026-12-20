class Solution:
    def findMode(self, root):
        stack, result = [], []
        last = None
        longest = repeat = 0
        while root or stack:
            while root:
                stack.append(root)
                root = root.left
            root = stack.pop()
            x = root.val
            repeat = repeat + 1 if x == last else 1
            last = x
            if repeat > longest:
                result = [x]
                longest = repeat
            elif repeat == longest:
                result.append(x)
            root = root.right
        return result
