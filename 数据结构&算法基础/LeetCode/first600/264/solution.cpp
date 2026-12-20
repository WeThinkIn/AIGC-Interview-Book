class Solution {
public:
    int nthUglyNumber(int n) {
        vector<long long> a(n);
        a[0] = 1;
        int i = 0, j = 0, k = 0;
        for (int p = 1; p < n; p++) {
            long long x = min(a[i] * 2, min(a[j] * 3, a[k] * 5));
            a[p] = x;
            if (a[i] * 2 == x) i++;
            if (a[j] * 3 == x) j++;
            if (a[k] * 5 == x) k++;
        }
        return (int)a[n - 1];
    }
};
