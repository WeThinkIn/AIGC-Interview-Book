class Solution {
    private boolean visit(long options, int pos, long used, long[] letters, long[] adjacent) {
        if (pos + 1 == letters.length) return options != 0;
        while (options != 0) {
            long step = options & -options;
            options ^= step;
            long next = adjacent[Long.numberOfTrailingZeros(step)] & letters[pos + 1] & ~used;
            if (next != 0 && visit(next, pos + 1, used | step, letters, adjacent)) return true;
        }
        return false;
    }
    public boolean exist(char[][] board, String word) {
        int m = board.length, n = board[0].length;
        if (word.length() > m * n) return false;
        long[] adjacent = new long[m * n], present = new long[128];
        int[] count = new int[128];
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++) {
                int p = i * n + j;
                long b = 1L << p;
                present[board[i][j]] |= b;
                count[board[i][j]]++;
                if (i > 0) adjacent[p] |= b >>> n;
                if (i + 1 < m) adjacent[p] |= b << n;
                if (j > 0) adjacent[p] |= b >>> 1;
                if (j + 1 < n) adjacent[p] |= b << 1;
            }
        int size = word.length();
        boolean flip = count[word.charAt(0)] > count[word.charAt(size - 1)];
        long[] allowed = new long[size];
        for (int i = 0; i < size; i++) {
            char c = word.charAt(flip ? size - 1 - i : i);
            if (--count[c] < 0) return false;
            allowed[i] = present[c];
        }
        return visit(allowed[0], 0, 0L, allowed, adjacent);
    }
}
