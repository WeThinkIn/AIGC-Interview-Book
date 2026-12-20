class Solution:
    def partitionLabels(self, s):
        last = {ch: s.rfind(ch) for ch in set(s)}
        answer = []
        start = 0
        while start < len(s):
            stop = last[s[start]]
            i = start + 1
            while i < stop:
                right = last[s[i]]
                if right > stop:
                    stop = right
                i += 1
            answer.append(stop - start + 1)
            start = stop + 1
        return answer
