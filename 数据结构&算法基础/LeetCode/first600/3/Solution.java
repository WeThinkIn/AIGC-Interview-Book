class Solution {
    public int lengthOfLongestSubstring(String s) {
        int[] last = new int[128];
        int start = 0, best = 0;
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            start = Math.max(start, last[c]);
            best = Math.max(best, i - start + 1);
            last[c] = i + 1;
        }
        return best;
    }
}
