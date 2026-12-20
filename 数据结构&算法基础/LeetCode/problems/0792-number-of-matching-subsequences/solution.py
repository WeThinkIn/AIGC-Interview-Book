from collections import defaultdict, Counter


class Solution:
    def numMatchingSubseq(self, s, words):
        waiting = defaultdict(list)
        for word, count in Counter(words).items():
            it = iter(word)
            waiting[next(it)].append((it, count))
        answer = 0
        for c in s:
            for it, count in waiting.pop(c, ()):
                after = next(it, None)
                if after is None:
                    answer += count
                else:
                    waiting[after].append((it, count))
        return answer
