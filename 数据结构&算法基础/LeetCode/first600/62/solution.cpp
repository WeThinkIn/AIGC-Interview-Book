class Solution {
public:
    int uniquePaths(int m, int n) {
        int r = min(m, n) - 1, total = m + n - 2;
        long long value = 1;
        for (int i = 1; i <= r; i++) value = value * (total - r + i) / i;
        return (int)value;
    }
};
