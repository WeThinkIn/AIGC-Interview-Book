class Solution:
    def cuttingBamboo(self, bamboo_len):
        if bamboo_len <= 3:
            return bamboo_len - 1
        q, r = divmod(bamboo_len, 3)
        mod = 1000000007
        return pow(3, q - (r == 1), mod) * (1, 4, 2)[r] % mod
