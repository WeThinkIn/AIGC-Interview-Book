class Solution {
    private static class Branch {
        Branch[] next = new Branch[26];
        boolean word;
    }
    public boolean wordBreak(String s, List<String> wordDict) {
        Branch root = new Branch();
        for (String w : wordDict) {
            Branch p = root;
            for (int i = 0; i < w.length(); i++) {
                int c = w.charAt(i) - 'a';
                if (p.next[c] == null) p.next[c] = new Branch();
                p = p.next[c];
            }
            p.word = true;
        }
        int n = s.length();
        boolean[] ok = new boolean[n + 1];
        ok[0] = true;
        for (int i = 0; i < n; i++)
            if (ok[i]) {
                Branch p = root;
                for (int j = i; j < n; j++) {
                    p = p.next[s.charAt(j) - 'a'];
                    if (p == null) break;
                    if (p.word) ok[j + 1] = true;
                }
                if (ok[n]) return true;
            }
        return ok[n];
    }
}
