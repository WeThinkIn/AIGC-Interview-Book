class Solution:
    def minInsertions(self, s):
        need = extra = 0
        for x in s:
            if x == "(":
                if need % 2:
                    extra += 1
                    need -= 1
                need += 2
            else:
                need -= 1
                if need < 0:
                    extra += 1
                    need += 2
        return extra + need
