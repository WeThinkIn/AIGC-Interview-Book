class Solution {
    private void dfs(
        int n, Map<String, List<String>> by, List<String> path, List<List<String>> out) {
        int k = path.size();
        if (k == n) {
            out.add(new ArrayList<>(path));
            return;
        }
        StringBuilder pref = new StringBuilder();
        for (String s : path)
            pref.append(s.charAt(k));
        for (String w : by.getOrDefault(pref.toString(), Collections.emptyList())) {
            path.add(w);
            dfs(n, by, path, out);
            path.remove(k);
        }
    }
    public List<List<String>> wordSquares(String[] words) {
        int n = words[0].length();
        Map<String, List<String>> by = new HashMap<>();
        for (String w : words)
            for (int i = 0; i < n; i++)
                by.computeIfAbsent(w.substring(0, i), s -> new ArrayList<>()).add(w);
        List<List<String>> out = new ArrayList<>();
        dfs(n, by, new ArrayList<>(), out);
        return out;
    }
}
