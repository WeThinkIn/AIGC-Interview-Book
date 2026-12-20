class Solution:
    def findEvenNumbers(self, digits):
        freq = [0] * 10
        for x in digits:
            freq[x] += 1
        ans = []
        for i in range(1, 10):
            if not freq[i]:
                continue
            freq[i] -= 1
            for j in range(10):
                if not freq[j]:
                    continue
                freq[j] -= 1
                for k in range(0, 10, 2):
                    if freq[k]:
                        ans.append(100 * i + 10 * j + k)
                freq[j] += 1
            freq[i] += 1
        return ans
