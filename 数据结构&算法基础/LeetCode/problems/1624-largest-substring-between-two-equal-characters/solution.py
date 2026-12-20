class Solution:
    def maxLengthBetweenEqualCharacters(self, s):
        first = {}
        answer = -1
        for i, x in enumerate(s):
            answer = max(answer, i - first.setdefault(x, i) - 1)
        return answer
