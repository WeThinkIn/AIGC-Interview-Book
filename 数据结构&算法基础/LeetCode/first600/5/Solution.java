class Solution {
    public String longestPalindrome(String s) {
        int m = 2 * s.length() + 1, center = 0, right = 0, best = 0, at = 0;
        int[] radius = new int[m];
        for (int i = 0; i < m; i++) {
            int r = i < right ? Math.min(right - i, radius[2 * center - i]) : 0;
            while (i - r > 0 && i + r + 1 < m
                && ((i - r - 1) % 2 == 0
                    || s.charAt((i - r - 1) / 2) == s.charAt((i + r + 1) / 2)))
                r++;
            radius[i] = r;
            if (i + r > right) {
                center = i;
                right = i + r;
            }
            if (r > best) {
                best = r;
                at = (i - r) / 2;
            }
        }
        return s.substring(at, at + best);
    }
}
