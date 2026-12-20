class Solution:
    def splitMessage(self, message, limit):
        n = len(message)
        digits = 0
        for parts in range(1, n + 1):
            width = len(str(parts))
            if limit <= 3 + 2 * width:
                return []
            digits += width
            if parts * (limit - 3 - width) - digits >= n:
                ans = []
                i = 0
                for j in range(1, parts + 1):
                    suffix = f"<{j}/{parts}>"
                    end = i + limit - len(suffix)
                    ans.append(message[i:end] + suffix)
                    i = end
                return ans
        return []
