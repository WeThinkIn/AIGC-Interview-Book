from collections import Counter


class Solution:
    def majorityFrequencyGroup(self, s):
        freq = Counter(s)
        groups = Counter(freq.values())
        goal = max(groups, key=lambda k: (groups[k], k))
        return "".join(c for c, v in freq.items() if v == goal)
