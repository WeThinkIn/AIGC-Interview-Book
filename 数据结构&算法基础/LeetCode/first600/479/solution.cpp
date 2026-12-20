class Solution {
public:
    int largestPalindrome(int n) {
        if (n == 1) return 9;
        long long base = 1;
        for (int i = 0; i < n; i++)
            base *= 10;
        for (long long gap = 1; gap <= 9 * base / 10; gap++) {
            long long high = base - gap, low = 0;
            for (long long x = high; x > 0; x /= 10)
                low = low * 10 + x % 10;
            for (long long carry = 0; carry <= (gap - 1) * (gap - 1) / base; carry++) {
                long long sum = gap + carry, prod = low + carry * base, disc = sum * sum - 4 * prod;
                if (disc < 0) continue;
                long long d = (long long)sqrt((double)disc);
                if (d * d != disc || (sum - d) % 2 != 0) continue;
                long long a = (sum - d) / 2, b = (sum + d) / 2;
                if (a >= 1 && b <= 9 * base / 10) return (int)((high * base + low) % 1337);
            }
        }
        return -1;
    }
};
