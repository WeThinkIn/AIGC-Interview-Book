class Solution:
    def longestDecomposition(self, text):
        i, j = 0, len(text)
        ans = 0
        while i < j:
            for k in range(1, (j - i) // 2 + 1):
                if text[i : i + k] == text[j - k : j]:
                    ans += 2
                    i += k
                    j -= k
                    break
            else:
                return ans + 1
        return ans
