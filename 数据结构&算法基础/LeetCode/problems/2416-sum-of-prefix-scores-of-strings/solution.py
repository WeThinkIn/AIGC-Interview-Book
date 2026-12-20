class Solution:
    def sumPrefixScores(self, words):
        n = len(words)
        idx = sorted(range(n), key=words.__getitem__)
        ans = list(map(len, words))
        common = []
        for i in range(1, n):
            x, y = words[idx[i - 1]], words[idx[i]]
            z = 0
            while z < min(len(x), len(y)) and x[z] == y[z]:
                z += 1
            common.append(z)
        for seq, align in ((range(n - 1), 1), (range(n - 2, -1, -1), 0)):
            stack = []
            total = 0
            for j in seq:
                value = common[j]
                cnt = 1
                while stack and stack[-1][0] >= value:
                    old, size = stack.pop()
                    total -= old * size
                    cnt += size
                stack.append((value, cnt))
                total += value * cnt
                ans[idx[j + align]] += total
        return ans
