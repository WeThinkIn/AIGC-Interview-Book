class Solution {
public:
    int maxSumSubmatrix(vector<vector<int>>& matrix, int k) {
        int m = matrix.size(), n = matrix[0].size(), best = INT_MIN;
        bool byRow = m <= n;
        int a = min(m, n), b = max(m, n);
        for (int l = 0; l < a; l++) {
            vector<int> sums(b);
            for (int r = l; r < a; r++) {
                set<int> prev{0};
                int s = 0;
                for (int j = 0; j < b; j++) {
                    sums[j] += byRow ? matrix[r][j] : matrix[j][r];
                    s += sums[j];
                    auto it = prev.lower_bound(s - k);
                    if (it != prev.end()) best = max(best, s - *it);
                    if (best == k) return k;
                    prev.insert(s);
                }
            }
        }
        return best;
    }
};
