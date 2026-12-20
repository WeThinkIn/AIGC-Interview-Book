class Solution {
    private boolean test(String a, String b, int i, int j, int len, byte[][][] memo) {
        if (memo[i][j][len] != 0)
            return memo[i][j][len] == 1;
        if (a.regionMatches(i, b, j, len)) {
            memo[i][j][len] = 1;
            return true;
        }
        int[] diff = new int[26];
        for (int k = 0; k < len; k++) {
            diff[a.charAt(i + k) - 'a']++;
            diff[b.charAt(j + k) - 'a']--;
        }
        for (int x : diff)
            if (x != 0) {
                memo[i][j][len] = -1;
                return false;
            }
        for (int k = 1; k < len; k++)
            if ((test(a, b, i, j, k, memo) && test(a, b, i + k, j + k, len - k, memo))
                || (test(a, b, i, j + len - k, k, memo)
                    && test(a, b, i + k, j, len - k, memo))) {
                memo[i][j][len] = 1;
                return true;
            }
        memo[i][j][len] = -1;
        return false;
    }

    public boolean isScramble(String s1, String s2) {
        if (s1.equals(s2))
            return true;
        int n = s1.length();
        return test(s1, s2, 0, 0, n, new byte[n][n][n + 1]);
    }
}
