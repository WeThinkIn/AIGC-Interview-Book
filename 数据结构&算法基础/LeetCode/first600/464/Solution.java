class Solution {
    private boolean win(int mask, int left, int m, byte[] memo) {
        if (memo[mask] != 0) return memo[mask] > 0;
        for (int x = m; x > 0; x--) {
            int bit = 1 << (x - 1);
            if ((mask & bit) != 0) continue;
            if (x >= left || !win(mask | bit, left - x, m, memo)) {
                memo[mask] = 1;
                return true;
            }
        }
        memo[mask] = -1;
        return false;
    }
    public boolean canIWin(int maxChoosableInteger, int desiredTotal) {
        int m = maxChoosableInteger, s = m * (m + 1) / 2;
        if (desiredTotal <= m) return true;
        if (s <= desiredTotal) return s == desiredTotal && m % 2 == 1;
        return win(0, desiredTotal, m, new byte[1 << m]);
    }
}
