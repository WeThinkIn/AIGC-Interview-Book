class Solution {
public:
    int nthSuperUglyNumber(int n, vector<int>& primes) {
        int m = primes.size();
        vector<int> at(m), a(n);
        vector<long long> next(m, 1);
        a[0] = 1;
        for (int i = 1; i < n; i++) {
            long long best = INT_MAX;
            for (int j = 0; j < m; j++) {
                if (next[j] == a[i - 1]) next[j] = (long long)primes[j] * a[at[j]++];
                best = min(best, next[j]);
            }
            a[i] = (int)best;
        }
        return a[n - 1];
    }
};
