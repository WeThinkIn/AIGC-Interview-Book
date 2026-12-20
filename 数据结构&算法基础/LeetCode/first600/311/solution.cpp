class Solution {
public:
    vector<vector<int>> multiply(vector<vector<int>>& mat1, vector<vector<int>>& mat2) {
        int m = mat1.size(), k = mat2.size(), n = mat2[0].size();
        vector<vector<int>> cols(k), out(m, vector<int>(n));
        for (int i = 0; i < k; i++)
            for (int j = 0; j < n; j++)
                if (mat2[i][j]) cols[i].push_back(j);
        for (int i = 0; i < m; i++)
            for (int x = 0; x < k; x++)
                if (mat1[i][x])
                    for (int j : cols[x])
                        out[i][j] += mat1[i][x] * mat2[x][j];
        return out;
    }
};
