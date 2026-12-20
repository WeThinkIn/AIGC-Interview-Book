class Solution {
    public int lengthOfLongestSubstringTwoDistinct(String s) {
        int[] counts = new int[256];
        int distinct = 0, ans = 0, l = 0;
        for (int i = 0; i < s.length(); i++) {
            if (counts[s.charAt(i)]++ == 0) distinct++;
            while (distinct > 2) {
                if (--counts[s.charAt(l++)] == 0) distinct--;
            }
            ans = Math.max(ans, i - l + 1);
        }
        return ans;
    }
}
