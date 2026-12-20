from collections import defaultdict


class Solution:
    def findLadders(self, beginWord, endWord, wordList):
        words = set(wordList)
        if endWord not in words:
            return []
        words.discard(beginWord)

        def patterns(word):
            for i in range(len(word)):
                yield word[:i] + "*" + word[i + 1 :]

        buckets = defaultdict(list)
        for word in words:
            for k in patterns(word):
                buckets[k].append(word)
        front = {beginWord}
        parents = defaultdict(list)
        while front and endWord not in front:
            requests = defaultdict(list)
            for u in front:
                for k in patterns(u):
                    if k in buckets:
                        requests[k].append(u)
            following = set()
            for k, prev in requests.items():
                for v in buckets.pop(k):
                    if v in words:
                        following.add(v)
                        parents[v].extend(prev)
            words -= following
            front = following
        if not front:
            return []
        out = []
        path = [endWord]
        work = [iter(parents[endWord])]
        while work:
            u = next(work[-1], None)
            if u is None:
                work.pop()
                path.pop()
            elif u == beginWord:
                out.append([beginWord] + path[::-1])
            else:
                path.append(u)
                work.append(iter(parents[u]))
        return out
