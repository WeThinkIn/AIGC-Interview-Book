class Solution {
    private void dfs(char[] s, int i, int j, List<String> ans) {
        if (i > j) {
            ans.add(new String(s));
            return;
        }
        for (int k = 0; k < 5; k++) {
            char a = "01689".charAt(k), b = "01986".charAt(k);
            if ((i == 0 && s.length > 1 && a == '0') || (i == j && a != b)) continue;
            s[i] = a;
            s[j] = b;
            dfs(s, i + 1, j - 1, ans);
        }
    }
    public List<String> findStrobogrammatic(int n) {
        List<String> ans = new ArrayList<>();
        dfs(new char[n], 0, n - 1, ans);
        return ans;
    }
}
