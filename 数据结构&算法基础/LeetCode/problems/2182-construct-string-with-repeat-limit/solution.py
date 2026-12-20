from collections import Counter


class Solution:
    def repeatLimitedString(self, s, repeatLimit):
        freq = Counter(s)
        chars = sorted(freq)
        ans = []
        while chars:
            ch = chars.pop()
            count = freq[ch]
            while count > repeatLimit:
                ans.append(ch * repeatLimit)
                count -= repeatLimit
                if not chars:
                    return "".join(ans)
                sep = chars[-1]
                ans.append(sep)
                freq[sep] -= 1
                if freq[sep] == 0:
                    chars.pop()
            ans.append(ch * count)
        return "".join(ans)
