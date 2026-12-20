from collections import Counter


class Solution:
    def recoverArray(self, n, sums):
        values = sorted(sums)
        answer = []
        for _ in range(n):
            gap = values[1] - values[0]
            count = Counter(values)
            low = []
            high = []
            for x in values:
                if count[x]:
                    count[x] -= 1
                    count[x + gap] -= 1
                    low.append(x)
                    high.append(x + gap)
            if 0 in low:
                answer.append(gap)
                values = low
            else:
                answer.append(-gap)
                values = high
        return answer
