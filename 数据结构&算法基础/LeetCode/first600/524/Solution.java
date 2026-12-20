class Solution {
    public String findLongestWord(String s, List<String> dictionary) {
        int n = s.length();
        int[][] next = new int[n + 1][26];
        Arrays.fill(next[n], n);
        for (int i = n - 1; i >= 0; i--) {
            System.arraycopy(next[i + 1], 0, next[i], 0, 26);
            next[i][s.charAt(i) - 'a'] = i;
        }
        String best = "";
        for (String w : dictionary) {
            if (w.length() < best.length()
                || (w.length() == best.length() && w.compareTo(best) >= 0))
                continue;
            int i = 0;
            for (int j = 0; j < w.length(); j++) {
                i = next[i][w.charAt(j) - 'a'] + 1;
                if (i > n) break;
            }
            if (i <= n) best = w;
        }
        return best;
    }
}
