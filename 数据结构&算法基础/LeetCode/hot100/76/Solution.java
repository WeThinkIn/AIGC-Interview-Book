class Solution {
    public String minWindow(String s, String t) {
        int[] need = new int[128];
        for (int i = 0; i < t.length(); i++) need[t.charAt(i)]++;
        int missing = t.length(), l = 0, at = -1, best = Integer.MAX_VALUE;
        for (int r = 0; r < s.length(); r++) {
            if (need[s.charAt(r)]-- > 0)
                missing--;
            while (missing == 0) {
                if (r - l + 1 < best) {
                    best = r - l + 1;
                    at = l;
                }
                if (++need[s.charAt(l++)] > 0)
                    missing++;
            }
        }
        return at < 0 ? "" : s.substring(at, at + best);
    }
}
