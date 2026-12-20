class Solution:
    def countPairs(self, root, distance):
        if distance < 2:
            return 0
        empty = [0] * distance
        counts = {}
        ans = 0
        stack = [(root, False)]
        while stack:
            x, done = stack.pop()
            if not x.left and not x.right:
                counts[x] = [1] + [0] * (distance - 1)
            elif not done:
                stack.append((x, True))
                if x.left:
                    stack.append((x.left, False))
                if x.right:
                    stack.append((x.right, False))
            else:
                a = counts.pop(x.left) if x.left else empty
                b = counts.pop(x.right) if x.right else empty
                prefix = 0
                for i in range(distance - 2, -1, -1):
                    prefix += b[distance - 2 - i]
                    ans += a[i] * prefix
                counts[x] = [0] + [a[i] + b[i] for i in range(distance - 1)]
        return ans
