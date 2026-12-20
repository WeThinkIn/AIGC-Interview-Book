from collections import Counter


class Solution:
    def largestWordCount(self, messages, senders):
        totals = Counter()
        for text, name in zip(messages, senders):
            totals[name] += text.count(" ") + 1
        return max(totals, key=lambda name: (totals[name], name))
