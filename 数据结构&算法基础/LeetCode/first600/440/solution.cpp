class Solution {
public:
    int findKthNumber(int n, int k) {
        int prefix = 1;
        --k;
        while (k > 0) {
            long long l = prefix, r = l + 1, count = 0;
            while (l <= n) {
                count += min((long long)n + 1, r) - l;
                l *= 10;
                r *= 10;
            }
            if (count <= k) {
                k -= (int)count;
                prefix++;
            } else {
                prefix *= 10;
                k--;
            }
        }
        return prefix;
    }
};
