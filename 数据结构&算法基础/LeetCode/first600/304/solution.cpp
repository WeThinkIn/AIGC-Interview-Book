class NumMatrix {
    vector<vector<long long>> s;

public:
    NumMatrix(vector<vector<int>>& a) : s(a.size() + 1, vector<long long>(a[0].size() + 1)) {
        for (int i = 0; i < a.size(); i++) {
            long long row = 0;
            for (int j = 0; j < a[0].size(); j++) {
                row += a[i][j];
                s[i + 1][j + 1] = s[i][j + 1] + row;
            }
        }
    }
    int sumRegion(int i, int j, int r, int c) {
        return s[r + 1][c + 1] - s[i][c + 1] - s[r + 1][j] + s[i][j];
    }
};
