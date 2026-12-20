class Solution:
    def maxDistance(self, colors):
        n = len(colors)
        i = 0
        while colors[i] == colors[-1]:
            i += 1
        j = n - 1
        while colors[j] == colors[0]:
            j -= 1
        return max(j, n - 1 - i)
