class Solution:
    def generateAbbreviations(self, word):
        ans = []
        buf = []

        def go(i, skip):
            if i == len(word):
                ans.append("".join(buf) + (str(skip) if skip else ""))
                return
            go(i + 1, skip + 1)
            if skip:
                buf.append(str(skip))
            buf.append(word[i])
            go(i + 1, 0)
            buf.pop()
            if skip:
                buf.pop()

        go(0, 0)
        return ans
