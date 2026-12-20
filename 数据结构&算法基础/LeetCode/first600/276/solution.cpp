class Solution {
public:
    int numWays(int n, int k) {
        if (n == 0) return 0;
        long long same = 0, diff = k;
        for (int i = 1; i < n; i++) {
            long long old = diff;
            diff = (diff + same) * (k - 1);
            same = old;
        }
        return (int)(same + diff);
    }
};
