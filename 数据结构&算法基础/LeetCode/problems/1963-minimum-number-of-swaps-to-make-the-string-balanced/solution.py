class Solution:
    def minSwaps(self, s):
        open_count = 0
        for c in s:
            if c == "[":
                open_count += 1
            elif open_count:
                open_count -= 1
        return (open_count + 1) // 2
