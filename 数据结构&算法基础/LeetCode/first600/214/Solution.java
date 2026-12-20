class Solution {
    public String shortestPalindrome(String s) {
        int n = s.length();
        int[] pi = new int[n];
        for (int i = 1, j = 0; i < n; i++) {
            while (j > 0 && s.charAt(i) != s.charAt(j))
                j = pi[j - 1];
            if (s.charAt(i) == s.charAt(j)) ++j;
            pi[i] = j;
        }
        int j = 0;
        for (int i = n - 1; i >= 0; i--) {
            while (j > 0 && s.charAt(i) != s.charAt(j))
                j = pi[j - 1];
            if (s.charAt(i) == s.charAt(j)) j++;
        }
        return new StringBuilder(2 * n - j).append(s, j, n).reverse().append(s).toString();
    }
}
