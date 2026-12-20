class Solution:
    def maximumSubsequenceCount(self, text, pattern):
        a, b = pattern
        count = total = 0
        for c in text:
            if c == b:
                total += count
            if c == a:
                count += 1
        return total + max(count, text.count(b))
