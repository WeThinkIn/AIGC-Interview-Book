class Solution:
    def findAllConcatenatedWordsInADict(self, words):
        words_set = set(words)
        lengths = sorted(set(map(len, words)))
        answer = []
        for word in words:
            n = len(word)
            good = [False] * (n + 1)
            good[0] = True
            for i in range(n):
                if not good[i]:
                    continue
                for size in lengths:
                    j = i + size
                    if j > n or size == n:
                        break
                    if word[i:j] in words_set:
                        good[j] = True
                if good[n]:
                    answer.append(word)
                    break
        return answer
