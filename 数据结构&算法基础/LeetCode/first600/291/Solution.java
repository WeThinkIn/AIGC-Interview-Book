class Solution {
    private boolean dfs(String pat, String s, int i, int j, String[] map, Set<String> used) {
        if (i == pat.length()) return j == s.length();
        int end = s.length() - (pat.length() - i - 1);
        if (j >= end) return false;
        int c = pat.charAt(i) - 'a';
        if (map[c] != null)
            return s.startsWith(map[c], j) && dfs(pat, s, i + 1, j + map[c].length(), map, used);
        for (int k = j + 1; k <= end; k++) {
            String t = s.substring(j, k);
            if (!used.add(t)) continue;
            map[c] = t;
            if (dfs(pat, s, i + 1, k, map, used)) return true;
            map[c] = null;
            used.remove(t);
        }
        return false;
    }
    public boolean wordPatternMatch(String pattern, String s) {
        return dfs(pattern, s, 0, 0, new String[26], new HashSet<>());
    }
}
