from collections import defaultdict
from string import ascii_lowercase


class Solution:
    def findLadders(self, beginWord, endWord, wordList):
        remaining = set(wordList)
        if endWord not in remaining:
            return []
        remaining.discard(beginWord)
        parents = defaultdict(list)
        frontier = {beginWord}
        while frontier and endWord not in frontier:
            nxt = set()
            for word in frontier:
                for i in range(len(word)):
                    left, right = word[:i], word[i + 1 :]
                    for ch in ascii_lowercase:
                        other = left + ch + right
                        if other in remaining:
                            parents[other].append(word)
                            nxt.add(other)
            remaining.difference_update(nxt)
            frontier = nxt
        if not frontier:
            return []
        out, path = [], [endWord]

        def emit(word):
            if word == beginWord:
                out.append(path[::-1])
                return
            for prev in parents[word]:
                path.append(prev)
                emit(prev)
                path.pop()

        emit(endWord)
        return out
