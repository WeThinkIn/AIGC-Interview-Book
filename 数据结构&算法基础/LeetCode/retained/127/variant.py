from string import ascii_lowercase


class Solution:
    def ladderLength(self, beginWord, endWord, wordList):
        words = set(wordList)
        if endWord not in words:
            return 0
        if beginWord == endWord:
            return 1
        left, right = {beginWord}, {endWord}
        words.discard(beginWord)
        words.discard(endWord)
        steps = 1
        while left and right:
            if len(left) > len(right):
                left, right = right, left
            following = set()
            for w in left:
                for i in range(len(w)):
                    a, b = w[:i], w[i + 1 :]
                    for c in ascii_lowercase:
                        candidate = a + c + b
                        if candidate in right:
                            return steps + 1
                        if candidate in words:
                            following.add(candidate)
                            words.remove(candidate)
            steps += 1
            left = following
        return 0
