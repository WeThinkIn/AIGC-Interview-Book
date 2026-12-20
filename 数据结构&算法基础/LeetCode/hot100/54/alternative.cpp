class Solution {
public:
    vector<int> spiralOrder(vector<vector<int>>& matrix) {
        int width = matrix[0].size(), height = matrix.size() - 1;
        vector<int> out;
        out.reserve(matrix.size() * width);
        int dr[] = {0, 1, 0, -1}, dc[] = {1, 0, -1, 0};
        int r = 0, c = -1;
        for (int dir = 0;; dir = (dir + 1) % 4) {
            int steps = dir % 2 == 0 ? width-- : height--;
            if (steps == 0) return out;
            while (steps-- > 0) {
                r += dr[dir];
                c += dc[dir];
                out.push_back(matrix[r][c]);
            }
        }
    }
};
