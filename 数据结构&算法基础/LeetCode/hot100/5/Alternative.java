class Solution {
    public String longestPalindrome(String s) {
        int n = s.length(), start = 0, best = 0;
        for (int i = 0; i < n;) {
            int left = i++;
            while (i < n && s.charAt(left) == s.charAt(i))
                ++i;
            int right = i;
            while (left > 0 && right < n && s.charAt(left - 1) == s.charAt(right)) {
                --left;
                ++right;
            }
            if (right - left > best) {
                start = left;
                best = right - left;
            }
        }
        return s.substring(start, start + best);
    }
}
