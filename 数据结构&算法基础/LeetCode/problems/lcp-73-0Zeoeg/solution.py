class Solution:
    def adventureCamp(self, expeditions):
        seen = {""}
        best, answer = 0, -1
        for i, line in enumerate(expeditions):
            before = len(seen)
            seen.update(line.split("->"))
            count = len(seen) - before
            if i and count > best:
                best, answer = count, i
        return answer
