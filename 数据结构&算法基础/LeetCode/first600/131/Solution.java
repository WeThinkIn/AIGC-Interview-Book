class Solution {
    private void split(
        String s, int i, boolean[][] pal, List<String> path, List<List<String>> out) {
        if (i == s.length()) {
            out.add(new ArrayList<>(path));
            return;
        }
        for (int j = i; j < s.length(); j++)
            if (pal[i][j]) {
                path.add(s.substring(i, j + 1));
                split(s, j + 1, pal, path, out);
                path.remove(path.size() - 1);
            }
    }
    public List<List<String>> partition(String s) {
        int n = s.length();
        boolean[][] pal = new boolean[n][n];
        for (int i = n - 1; i >= 0; i--)
            for (int j = i; j < n; j++)
                pal[i][j] = s.charAt(i) == s.charAt(j) && (j - i < 2 || pal[i + 1][j - 1]);
        List<List<String>> out = new ArrayList<>();
        split(s, 0, pal, new ArrayList<>(), out);
        return out;
    }
}
