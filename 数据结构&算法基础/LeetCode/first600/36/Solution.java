class Solution {
    public boolean isValidSudoku(char[][] board) {
        int[] row = new int[9], col = new int[9], box = new int[9];
        for (int i = 0; i < 9; i++)
            for (int j = 0; j < 9; j++) {
                if (board[i][j] == '.')
                    continue;
                int k = i / 3 * 3 + j / 3, bit = 1 << (board[i][j] - '1');
                if (((row[i] | col[j] | box[k]) & bit) != 0)
                    return false;
                row[i] |= bit;
                col[j] |= bit;
                box[k] |= bit;
            }
        return true;
    }
}
