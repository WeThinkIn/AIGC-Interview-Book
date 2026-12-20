class Solution {
    public boolean checkInclusion(String s1, String s2) {
        int[] need = new int[26];
        int n = s1.length(), left = n;
        for (int i = 0; i < n; i++)
            need[s1.charAt(i) - 'a']++;
        for (int i = 0; i < s2.length(); i++) {
            if (need[s2.charAt(i) - 'a']-- > 0) left--;
            if (i >= n && ++need[s2.charAt(i - n) - 'a'] > 0) left++;
            if (left == 0) return true;
        }
        return false;
    }
}
