from collections import Counter


class Solution:
    def dismantlingAction(self, arr):
        count = Counter(arr)
        return next((ch for ch, times in count.items() if times == 1), " ")
