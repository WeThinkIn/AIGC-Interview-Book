class Solution {
    private void dfs(
        String s, int target, int i, long value, long last, StringBuilder path, List<String> ans) {
        if (i == s.length()) {
            if (value == target) ans.add(path.toString());
            return;
        }
        long x = 0;
        int start = path.length();
        for (int j = i; j < s.length(); j++) {
            if (j != i && s.charAt(i) == '0') break;
            x = x * 10 + s.charAt(j) - '0';
            if (i != 0) path.append('+');
            path.append(s, i, j + 1);
            if (i == 0)
                dfs(s, target, j + 1, x, x, path, ans);
            else {
                dfs(s, target, j + 1, value + x, x, path, ans);
                path.setCharAt(start, '-');
                dfs(s, target, j + 1, value - x, -x, path, ans);
                path.setCharAt(start, '*');
                dfs(s, target, j + 1, value - last + last * x, last * x, path, ans);
            }
            path.setLength(start);
        }
    }
    public List<String> addOperators(String num, int target) {
        List<String> ans = new ArrayList<>();
        dfs(num, target, 0, 0, 0, new StringBuilder(), ans);
        return ans;
    }
}
