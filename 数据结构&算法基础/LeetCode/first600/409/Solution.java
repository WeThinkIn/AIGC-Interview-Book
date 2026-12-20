class Solution {
    public int longestPalindrome(String s) {
        int[] count = new int[128];
        int pairs = 0;
        for (int i = 0; i < s.length(); i++)
            if (++count[s.charAt(i)] % 2 == 0) pairs += 2;
        return pairs + (pairs < s.length() ? 1 : 0);
    }
}
