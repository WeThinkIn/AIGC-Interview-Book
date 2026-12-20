class Solution {
    private void dfs(String s, int i, int cnt, StringBuilder path, List<String> out) {
        int len = path.length();
        if (i < s.length()) dfs(s, i + 1, cnt + 1, path, out);
        if (cnt != 0) path.append(cnt);
        if (i == s.length())
            out.add(path.toString());
        else {
            path.append(s.charAt(i));
            dfs(s, i + 1, 0, path, out);
        }
        path.setLength(len);
    }
    public List<String> generateAbbreviations(String word) {
        List<String> out = new ArrayList<>();
        dfs(word, 0, 0, new StringBuilder(), out);
        return out;
    }
}
