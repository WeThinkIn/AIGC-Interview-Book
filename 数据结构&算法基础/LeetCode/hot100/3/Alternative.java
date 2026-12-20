class Solution {
    public int lengthOfLongestSubstring(String s) {
        boolean[] inside = new boolean[128];
        int l = 0, best = 0;
        for (int r = 0; r < s.length(); r++) {
            char c = s.charAt(r);
            while (inside[c])
                inside[s.charAt(l++)] = false;
            inside[c] = true;
            best = Math.max(best, r - l + 1);
        }
        return best;
    }
}
