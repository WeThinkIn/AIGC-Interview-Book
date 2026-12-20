class Solution {
public:
    int orangesRotting(vector<vector<int>>& grid) {
        unsigned char cells[144]{}, pending[100];
        int head = 0, tail = 0, fresh = 0;
        for (int r = 0; r < grid.size(); r++)
            for (int c = 0; c < grid[r].size(); c++) {
                int id = (r + 1) * 12 + c + 1;
                if (grid[r][c] == 1) {
                    cells[id] = 1;
                    ++fresh;
                } else if (grid[r][c] == 2) {
                    pending[tail++] = id;
                }
            }
        int minutes = 0;
        while (head < tail && fresh) {
            int end = tail;
            ++minutes;
            while (head < end) {
                int i = pending[head++];
                for (int j : {i - 1, i + 1, i - 12, i + 12}) {
                    if (!cells[j]) continue;
                    cells[j] = 0;
                    --fresh;
                    pending[tail++] = j;
                }
            }
        }
        return fresh ? -1 : minutes;
    }
};
