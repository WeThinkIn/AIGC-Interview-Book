class Solution {
public:
    int countDigitOne(int n) {
        long long ans = 0;
        for (long long w = 1; w <= n; w *= 10) {
            long long rem = n % (10 * w);
            ans += n / (10 * w) * w;
            if (rem >= w) ans += min(w, rem - w + 1);
        }
        return (int)ans;
    }
};
