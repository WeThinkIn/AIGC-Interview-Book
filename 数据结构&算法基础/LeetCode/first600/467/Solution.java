class Solution {
    public int findSubstringInWraproundString(String s) {
        int[] best = new int[26];
        int prev = -2, len = 0, ans = 0;
        for (int i = 0; i < s.length(); i++) {
            int x = s.charAt(i) - 'a';
            len = (prev + 1) % 26 == x ? len + 1 : 1;
            if (len > best[x]) {
                ans += len - best[x];
                best[x] = len;
            }
            prev = x;
        }
        return ans;
    }
}
