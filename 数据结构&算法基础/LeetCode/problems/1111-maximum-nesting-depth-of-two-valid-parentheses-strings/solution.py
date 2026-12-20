class Solution:
    def maxDepthAfterSplit(self, seq):
        depth = 0
        answer = []
        for c in seq:
            if c == "(":
                depth += 1
                answer.append(depth & 1)
            else:
                answer.append(depth & 1)
                depth -= 1
        return answer
