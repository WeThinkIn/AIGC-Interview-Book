class Solution {
public:
    int longestLine(vector<vector<int>>& mat) {
        int n = mat[0].size(), ans = 0;
        vector<int> up(n), diag(n), anti(n + 1);
        for (auto& row : mat) {
            int left = 0, prev = 0;
            for (int j = 0; j < n; j++) {
                int old = diag[j];
                if (row[j] == 0)
                    left = up[j] = diag[j] = anti[j] = 0;
                else {
                    left++;
                    up[j]++;
                    diag[j] = prev + 1;
                    anti[j] = anti[j + 1] + 1;
                    ans = max(ans, max(max(left, up[j]), max(diag[j], anti[j])));
                }
                prev = old;
            }
        }
        return ans;
    }
};
