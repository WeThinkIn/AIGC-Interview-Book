class Solution:
    def maxChunksToSorted(self, arr):
        high = answer = 0
        for i, x in enumerate(arr):
            high = max(high, x)
            answer += high == i
        return answer
