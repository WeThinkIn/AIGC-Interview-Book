class Solution {
    public boolean canWin(String currentState) {
        int n = currentState.length();
        int[] sg = new int[n + 1], seen = new int[2 * n + 2];
        for (int len = 2; len <= n; len++) {
            for (int i = 0; i <= len - 2; i++)
                seen[sg[i] ^ sg[len - i - 2]] = len;
            while (seen[sg[len]] == len)
                sg[len]++;
        }
        int ans = 0, run = 0;
        for (int i = 0; i < n; i++) {
            if (currentState.charAt(i) == '+')
                run++;
            else {
                ans ^= sg[run];
                run = 0;
            }
        }
        return (ans ^ sg[run]) != 0;
    }
}
