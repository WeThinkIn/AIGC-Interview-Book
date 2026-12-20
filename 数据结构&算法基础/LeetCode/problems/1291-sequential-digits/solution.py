class Solution:
    def sequentialDigits(self, low, high):
        digits = "123456789"
        ans = []
        for length in range(len(str(low)), min(9, len(str(high))) + 1):
            for i in range(10 - length):
                x = int(digits[i : i + length])
                if low <= x <= high:
                    ans.append(x)
        return ans
