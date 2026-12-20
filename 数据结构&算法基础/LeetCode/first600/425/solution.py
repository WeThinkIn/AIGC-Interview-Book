from collections import defaultdict


class Solution:
    def wordSquares(self, words):
        width = len(words[0])
        index = defaultdict(list)
        for w in words:
            for k in range(width):
                index[w[:k]].append(w)
        answers = []
        path = []

        def visit(k):
            if k == width:
                answers.append(path.copy())
                return
            prefix = "".join(w[k] for w in path)
            for word in index.get(prefix, ()):
                path.append(word)
                visit(k + 1)
                path.pop()

        visit(0)
        return answers
