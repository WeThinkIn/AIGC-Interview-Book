class Solution {
public:
    string nearestPalindromic(string n) {
        int len = n.size();
        long long x = stoll(n), prefix = stoll(n.substr(0, (len + 1) / 2));
        long long scale = 1;
        for (int i = 0; i < len; i++)
            scale *= 10;
        long long best = scale / 10 - 1;
        for (int delta = -1; delta <= 2; delta++) {
            long long v = prefix + delta;
            if (delta == 2)
                v = scale + 1;
            else {
                long long tail = len % 2 == 1 ? v / 10 : v;
                while (tail > 0) {
                    v = v * 10 + tail % 10;
                    tail /= 10;
                }
            }
            if (v == x) continue;
            long long d = abs(v - x), old = abs(best - x);
            if (d < old || (d == old && v < best)) best = v;
        }
        return to_string(best);
    }
};
