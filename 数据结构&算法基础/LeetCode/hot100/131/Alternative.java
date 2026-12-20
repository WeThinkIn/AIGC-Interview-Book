class Solution {
    private void split(
        String s, List<List<Integer>> ends, int i, List<String> path, List<List<String>> out) {
        if (i == s.length()) {
            out.add(new ArrayList<>(path));
            return;
        }
        for (int end : ends.get(i)) {
            path.add(s.substring(i, end));
            split(s, ends, end, path, out);
            path.remove(path.size() - 1);
        }
    }
    public List<List<String>> partition(String s) {
        int n = s.length();
        List<List<Integer>> ends = new ArrayList<>();
        for (int i = 0; i < n; i++)
            ends.add(new ArrayList<>());
        for (int center = 0; center < n; center++)
            for (int k = 0; k <= 1; k++) {
                for (int i = center, j = center + k; i >= 0 && j < n && s.charAt(i) == s.charAt(j);
                    --i, ++j)
                    ends.get(i).add(j + 1);
            }
        List<List<String>> out = new ArrayList<>();
        split(s, ends, 0, new ArrayList<>(), out);
        return out;
    }
}
