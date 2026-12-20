class Solution {
    public List<String> wordsAbbreviation(List<String> words) {
        int n = words.size();
        Integer[] ids = new Integer[n];
        int[] keep = new int[n];
        Arrays.fill(keep, 1);
        for (int i = 0; i < n; i++)
            ids[i] = i;
        Arrays.sort(ids, (i, j) -> {
            String a = words.get(i), b = words.get(j);
            int m = a.length();
            if (m != b.length()) return m - b.length();
            if (a.charAt(m - 1) != b.charAt(m - 1)) return a.charAt(m - 1) - b.charAt(m - 1);
            return a.compareTo(b);
        });
        for (int k = 1; k < n; k++) {
            int i = ids[k - 1], j = ids[k];
            String a = words.get(i), b = words.get(j);
            int m = a.length();
            if (m != b.length() || a.charAt(m - 1) != b.charAt(m - 1)) continue;
            int p = 0;
            while (p < m && a.charAt(p) == b.charAt(p))
                p++;
            keep[i] = Math.max(keep[i], p + 1);
            keep[j] = p + 1;
        }
        List<String> ans = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            String w = words.get(i);
            int d = w.length() - keep[i] - 1;
            ans.add(d > 1 ? w.substring(0, keep[i]) + d + w.charAt(w.length() - 1) : w);
        }
        return ans;
    }
}
