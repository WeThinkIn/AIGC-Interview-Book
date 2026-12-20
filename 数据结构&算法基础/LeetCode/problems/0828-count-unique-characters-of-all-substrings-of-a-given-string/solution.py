class Solution:
    def uniqueLetterString(self, s):
        recent = {}
        answer = 0
        for i, c in enumerate(s):
            a, b = recent.get(c, (-1, -1))
            answer += (b - a) * (i - b)
            recent[c] = (b, i)
        for a, b in recent.values():
            answer += (b - a) * (len(s) - b)
        return answer
