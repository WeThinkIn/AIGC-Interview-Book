class Solution {
public:
    string smallestGoodBase(string n) {
        long long x = stoll(n);
        for (int len = 60; len >= 3; len--) {
            long long l = 2, r = min(x - 1, 1LL << ((60 + len - 2) / (len - 1)));
            while (l <= r) {
                long long mid = l + (r - l) / 2, total = 1;
                for (int j = 1; j < len; j++) {
                    if (total > (x - 1) / mid) {
                        total = x + 1;
                        break;
                    }
                    total = total * mid + 1;
                }
                if (total == x) return to_string(mid);
                if (total < x)
                    l = mid + 1;
                else
                    r = mid - 1;
            }
        }
        return to_string(x - 1);
    }
};
