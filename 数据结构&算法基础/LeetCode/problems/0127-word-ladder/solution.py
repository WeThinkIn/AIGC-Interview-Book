from collections import defaultdict


class Solution:
    def ladderLength(self, beginWord, endWord, wordList):
        words = set(wordList)
        if endWord not in words:
            return 0
        buckets = defaultdict(list)
        for w in words:
            for i in range(len(w)):
                buckets[w[:i] + "*" + w[i + 1 :]].append(w)
        q = [beginWord]
        seen = {beginWord}
        distance = 1
        while q:
            more = []
            for w in q:
                if w == endWord:
                    return distance
                for i in range(len(w)):
                    for z in buckets.pop(w[:i] + "*" + w[i + 1 :], ()):
                        if z not in seen:
                            seen.add(z)
                            more.append(z)
            q = more
            distance += 1
        return 0
