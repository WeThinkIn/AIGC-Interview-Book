class Solution {
    public int characterReplacement(String s, int k) {
        int[] f = new int[26];
        int best = 0, l = 0;
        for (int r = 0; r < s.length(); r++) {
            best = Math.max(best, ++f[s.charAt(r) - 'A']);
            if (r - l + 1 > best + k) --f[s.charAt(l++) - 'A'];
        }
        return s.length() - l;
    }
}
