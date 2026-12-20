from collections import defaultdict


class Solution:
    def wordsAbbreviation(self, words):
        groups = defaultdict(list)
        for i, w in enumerate(words):
            groups[len(w), w[-1]].append((w, i))
        ans = words.copy()
        for group in groups.values():
            group.sort()
            keep = [1] * len(group)
            for k in range(1, len(group)):
                a, b = group[k - 1][0], group[k][0]
                j = 0
                while a[j] == b[j]:
                    j += 1
                keep[k - 1] = max(keep[k - 1], j + 1)
                keep[k] = j + 1
            for (w, i), k in zip(group, keep):
                omit = len(w) - 1 - k
                if omit > 1:
                    ans[i] = w[:k] + str(omit) + w[-1]
        return ans
