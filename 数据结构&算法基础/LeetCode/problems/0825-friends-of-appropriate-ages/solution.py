from collections import Counter


class Solution:
    def numFriendRequests(self, ages):
        frequency = Counter(ages)
        prefix = [0] * 121
        for i in range(1, 121):
            prefix[i] = prefix[i - 1] + frequency[i]
        return sum(
            cnt * (prefix[x] - prefix[x // 2 + 7] - 1)
            for x, cnt in frequency.items()
            if x >= 15
        )
