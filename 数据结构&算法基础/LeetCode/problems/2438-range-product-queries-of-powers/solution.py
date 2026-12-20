class Solution:
    def productQueries(self, n, queries):
        prefix = [0]
        while n:
            bit = n & -n
            prefix.append(prefix[-1] + bit.bit_length() - 1)
            n -= bit
        powers = [1]
        for _ in range(prefix[-1]):
            powers.append(powers[-1] * 2 % 1000000007)
        return [powers[prefix[r + 1] - prefix[l]] for l, r in queries]
