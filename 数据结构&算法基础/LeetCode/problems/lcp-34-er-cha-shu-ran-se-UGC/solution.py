class Solution:
    def maxValue(self, root, k):
        stack = [(root, False)]
        done = []
        empty = [0] + [float("-inf")] * k
        while stack:
            node, seen = stack.pop()
            if not node:
                done.append(empty)
            elif seen:
                b = done.pop()
                a = done.pop()
                dp = [max(a) + max(b)] + [float("-inf")] * k
                for x in range(k):
                    if a[x] == float("-inf"):
                        continue
                    for y in range(k - x):
                        score = node.val + a[x] + b[y]
                        if score > dp[x + y + 1]:
                            dp[x + y + 1] = score
                done.append(dp)
            else:
                stack.extend(((node, True), (node.right, False), (node.left, False)))
        return max(done[0])
