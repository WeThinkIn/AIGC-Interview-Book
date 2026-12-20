class Solution:
    def largestInteger(self, num):
        digits = list(map(int, str(num)))
        buckets = [[], []]
        for d in sorted(digits):
            buckets[d % 2].append(d)
        result = 0
        for d in digits:
            result = result * 10 + buckets[d % 2].pop()
        return result
