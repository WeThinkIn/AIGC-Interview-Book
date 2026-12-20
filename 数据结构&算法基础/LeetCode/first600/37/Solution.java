class Solution {
    private final int[] row = new int[9], col = new int[9], box = new int[9],
                        empty = new int[81];
    boolean fillCell(char[][] board, int left) {
        if (left == 0)
            return true;
        int pick = 0, best = 10;
        for (int k = 0; k < left; k++) {
            int p = empty[k], i = p / 9, j = p % 9, b = i / 3 * 3 + j / 3;
            int choices = Integer.bitCount(511 & ~(row[i] | col[j] | box[b]));
            if (choices < best) {
                pick = k;
                best = choices;
                if (best <= 1)
                    break;
            }
        }
        int p = empty[pick], i = p / 9, j = p % 9, b = i / 3 * 3 + j / 3;
        empty[pick] = empty[left - 1];
        empty[left - 1] = p;
        for (int bits = 511 & ~(row[i] | col[j] | box[b]); bits != 0; bits &= bits - 1) {
            int x = bits & -bits;
            board[i][j] = (char) ('1' + Integer.numberOfTrailingZeros(x));
            row[i] |= x;
            col[j] |= x;
            box[b] |= x;
            if (fillCell(board, left - 1))
                return true;
            row[i] ^= x;
            col[j] ^= x;
            box[b] ^= x;
        }
        board[i][j] = '.';
        return false;
    }

    public void solveSudoku(char[][] board) {
        int left = 0;
        for (int i = 0; i < 9; i++) row[i] = col[i] = box[i] = 0;
        for (int i = 0; i < 9; i++)
            for (int j = 0; j < 9; j++) {
                if (board[i][j] == '.')
                    empty[left++] = 9 * i + j;
                else {
                    int x = 1 << (board[i][j] - '1');
                    row[i] |= x;
                    col[j] |= x;
                    box[i / 3 * 3 + j / 3] |= x;
                }
            }
        fillCell(board, left);
    }
}
