from collections import Counter


class Solution:
    def maxScoreWords(self, words, letters, score):
        available = Counter(letters)
        items = []
        for w in words:
            cost = Counter(w)
            if not cost - available:
                items.append((sum(score[ord(c) - 97] for c in w), list(cost.items())))
        items.sort(reverse=True)
        remain = [0] * (len(items) + 1)
        for i in range(len(items) - 1, -1, -1):
            remain[i] = remain[i + 1] + items[i][0]
        best = 0

        def visit(i, total):
            nonlocal best
            if total + remain[i] <= best:
                return
            if i == len(items):
                best = total
                return
            value, need = items[i]
            if all(available[c] >= k for c, k in need):
                for c, k in need:
                    available[c] -= k
                visit(i + 1, total + value)
                for c, k in need:
                    available[c] += k
            visit(i + 1, total)

        visit(0, 0)
        return best
