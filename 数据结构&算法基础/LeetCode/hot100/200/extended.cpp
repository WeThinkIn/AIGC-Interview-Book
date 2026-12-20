class Solution {
public:
    int numIslands(vector<vector<char>>& grid) {
        int rows = grid.size(), cols = grid[0].size(), count = 0;
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                if (grid[i][j] != '1') continue;
                ++count;
                int r = i, c = j;
                grid[r][c] = 'S';
                while (true) {
                    if (c + 1 < cols && grid[r][c + 1] == '1')
                        grid[r][++c] = 'L';
                    else if (r + 1 < rows && grid[r + 1][c] == '1')
                        grid[++r][c] = 'U';
                    else if (c > 0 && grid[r][c - 1] == '1')
                        grid[r][--c] = 'R';
                    else if (r > 0 && grid[r - 1][c] == '1')
                        grid[--r][c] = 'D';
                    else {
                        char back = grid[r][c];
                        grid[r][c] = '0';
                        if (back == 'S') break;
                        if (back == 'L')
                            --c;
                        else if (back == 'U')
                            --r;
                        else if (back == 'R')
                            ++c;
                        else
                            ++r;
                    }
                }
            }
        }
        return count;
    }
};
