from collections import Counter


class Solution:
    def isNStraightHand(self, hand, groupSize):
        if len(hand) % groupSize:
            return False
        count = Counter(hand)
        for start in sorted(count):
            many = count[start]
            if not many:
                continue
            for x in range(start, start + groupSize):
                if count[x] < many:
                    return False
                count[x] -= many
        return True
