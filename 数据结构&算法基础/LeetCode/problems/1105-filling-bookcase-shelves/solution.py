class Solution:
    def minHeightShelves(self, books, shelfWidth):
        n = len(books)
        dp = [0] + [float("inf")] * n
        for i in range(1, n + 1):
            width = height = 0
            for j in range(i - 1, -1, -1):
                w, h = books[j]
                width += w
                if width > shelfWidth:
                    break
                height = max(height, h)
                dp[i] = min(dp[i], dp[j] + height)
        return dp[n]
