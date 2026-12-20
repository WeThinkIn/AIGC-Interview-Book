class Solution {
    int solve(int full, int col, int l, int r) {
        if (col == full)
            return 1;
        int count = 0;
        for (int mask = full & ~(col | l | r); mask != 0; mask &= mask - 1) {
            int bit = mask & -mask;
            count += solve(full, col | bit, (l | bit) << 1, (r | bit) >> 1);
        }
        return count;
    }

    public int totalNQueens(int n) {
        int full = (1 << n) - 1, ans = 0;
        for (int i = 0; i < n / 2; i++) {
            int x = 1 << i;
            ans += 2 * solve(full, x, x << 1, x >> 1);
        }
        if (n % 2 == 1) {
            int x = 1 << (n / 2);
            ans += solve(full, x, x << 1, x >> 1);
        }
        return ans;
    }
}
