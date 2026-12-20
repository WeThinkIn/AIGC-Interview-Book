class Solution:
    def maxNumOfSubstrings(self, s):
        first = {}
        last = {}
        for i, ch in enumerate(s):
            first.setdefault(ch, i)
            last[ch] = i
        intervals = []
        for ch, start in first.items():
            end = last[ch]
            i = start
            while i <= end:
                c = s[i]
                if first[c] < start:
                    break
                end = max(end, last[c])
                i += 1
            else:
                if intervals and start <= intervals[-1][1]:
                    intervals[-1] = (start, end)
                else:
                    intervals.append((start, end))
        return [s[a : b + 1] for a, b in intervals]
