class Solution {
public:
    vector<int> findDiagonalOrder(vector<vector<int>>& mat) {
        int m = mat.size(), n = mat[0].size(), pos = 0;
        vector<int> out(m * n);
        for (int d = 0; d < m + n - 1; d++) {
            int a = max(0, d - n + 1), b = min(d, m - 1);
            if (d % 2 == 0) {
                for (int i = b; i >= a; i--)
                    out[pos++] = mat[i][d - i];
            } else {
                for (int i = a; i <= b; i++)
                    out[pos++] = mat[i][d - i];
            }
        }
        return out;
    }
};
