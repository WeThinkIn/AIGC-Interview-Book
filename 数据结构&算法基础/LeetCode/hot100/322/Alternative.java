class Solution {
    public int coinChange(int[] coins, int amount) {
        if (amount == 0) return 0;
        boolean[] seen = new boolean[amount + 1];
        int[] queue = new int[amount + 1];
        int l = 0, r = 1, depth = 0;
        while (l < r) {
            int end = r;
            ++depth;
            while (l < end) {
                int x = queue[l++];
                for (int c : coins) {
                    if (c > amount - x) continue;
                    if (c == amount - x) return depth;
                    if (!seen[x + c]) {
                        seen[x + c] = true;
                        queue[r++] = x + c;
                    }
                }
            }
        }
        return -1;
    }
}
