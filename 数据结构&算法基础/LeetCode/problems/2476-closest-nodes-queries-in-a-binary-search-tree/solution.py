from bisect import bisect_left


class Solution:
    def closestNodes(self, root, queries):
        values = []
        stack = []
        while root or stack:
            while root:
                stack.append(root)
                root = root.left
            root = stack.pop()
            values.append(root.val)
            root = root.right
        ans = []
        for x in queries:
            i = bisect_left(values, x)
            if i < len(values) and values[i] == x:
                ans.append([x, x])
            else:
                ans.append(
                    [values[i - 1] if i else -1, values[i] if i < len(values) else -1]
                )
        return ans
