class Solution {
    private boolean search(char[][] b, int i, int j, String s, int k) {
        if (i < 0 || i >= b.length || j < 0 || j >= b[0].length || b[i][j] != s.charAt(k))
            return false;
        if (k + 1 == s.length())
            return true;
        b[i][j] = 0;
        boolean ok = search(b, i + 1, j, s, k + 1) || search(b, i - 1, j, s, k + 1)
            || search(b, i, j + 1, s, k + 1) || search(b, i, j - 1, s, k + 1);
        b[i][j] = s.charAt(k);
        return ok;
    }
    public boolean exist(char[][] board, String word) {
        if (word.length() > board.length * board[0].length)
            return false;
        int[] count = new int[128];
        for (char[] row : board)
            for (char c : row) count[c]++;
        if (count[word.charAt(0)] > count[word.charAt(word.length() - 1)])
            word = new StringBuilder(word).reverse().toString();
        for (int i = 0; i < word.length(); i++)
            if (--count[word.charAt(i)] < 0)
                return false;
        for (int i = 0; i < board.length; i++)
            for (int j = 0; j < board[0].length; j++)
                if (search(board, i, j, word, 0))
                    return true;
        return false;
    }
}
