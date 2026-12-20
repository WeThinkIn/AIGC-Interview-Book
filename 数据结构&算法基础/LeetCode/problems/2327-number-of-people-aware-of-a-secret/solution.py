class Solution:
    def peopleAwareOfSecret(self, n, delay, forget):
        mod = 1000000007
        birth = [0] * n
        birth[0] = 1
        sharing = 0
        for day in range(1, n):
            if day >= delay:
                sharing += birth[day - delay]
            if day >= forget:
                sharing -= birth[day - forget]
            sharing %= mod
            birth[day] = sharing
        return sum(birth[n - forget :]) % mod
