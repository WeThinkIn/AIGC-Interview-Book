class NumMatrix {
    vector<vector<int>> a, bit;
    int prefix(int r, int c) {
        int ans = 0;
        for (int i = r; i > 0; i -= i & -i)
            for (int j = c; j > 0; j -= j & -j)
                ans += bit[i][j];
        return ans;
    }

public:
    NumMatrix(vector<vector<int>>& matrix)
        : a(matrix.size(), vector<int>(matrix[0].size())),
          bit(matrix.size() + 1, vector<int>(matrix[0].size() + 1)) {
        for (int i = 0; i < a.size(); i++)
            for (int j = 0; j < a[0].size(); j++)
                update(i, j, matrix[i][j]);
    }
    void update(int r, int c, int val) {
        int delta = val - a[r][c];
        a[r][c] = val;
        for (int i = r + 1; i < bit.size(); i += i & -i)
            for (int j = c + 1; j < bit[i].size(); j += j & -j)
                bit[i][j] += delta;
    }
    int sumRegion(int i, int j, int r, int c) {
        return prefix(r + 1, c + 1) - prefix(r + 1, j) - prefix(i, c + 1) + prefix(i, j);
    }
};
