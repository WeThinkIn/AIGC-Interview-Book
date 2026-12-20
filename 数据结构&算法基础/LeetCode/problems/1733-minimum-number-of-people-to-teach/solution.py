from collections import Counter


class Solution:
    def minimumTeachings(self, n, languages, friendships):
        known = [set(row) for row in languages]
        need = set()
        for u, v in friendships:
            if known[u - 1].isdisjoint(known[v - 1]):
                need.update((u - 1, v - 1))
        freq = Counter(x for i in need for x in languages[i])
        return len(need) - max(freq.values(), default=0)
