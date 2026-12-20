from collections import Counter


class Solution:
    def wordSubsets(self, words1, words2):
        need = Counter()
        for w in words2:
            for c, k in Counter(w).items():
                if k > need[c]:
                    need[c] = k
        if sum(need.values()) > 10:
            return []
        items = sorted(need.items(), key=lambda p: -p[1])
        return [w for w in words1 if all(w.count(c) >= k for c, k in items)]
