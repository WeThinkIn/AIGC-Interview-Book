class Solution {
public:
    bool canIWin(int maxChoosableInteger, int desiredTotal) {
        int m = maxChoosableInteger, s = m * (m + 1) / 2;
        if (desiredTotal <= m) return true;
        if (s <= desiredTotal) return s == desiredTotal && m % 2 == 1;
        vector<signed char> memo(1 << m);
        auto win = [&](auto&& self, int mask, int left) -> bool {
            if (memo[mask]) return memo[mask] > 0;
            for (int x = m; x > 0; x--) {
                int bit = 1 << (x - 1);
                if (mask & bit) continue;
                if (x >= left || !self(self, mask | bit, left - x)) {
                    memo[mask] = 1;
                    return true;
                }
            }
            memo[mask] = -1;
            return false;
        };
        return win(win, 0, desiredTotal);
    }
};
