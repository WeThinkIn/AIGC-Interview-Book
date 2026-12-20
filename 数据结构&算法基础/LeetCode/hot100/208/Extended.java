class Trie {
    private Trie[] children;
    private String sample;
    private int end;
    private boolean terminal;
    public Trie() {}
    private Trie(String s, int e, boolean word) {
        sample = s;
        end = e;
        terminal = word;
    }
    public void insert(String word) {
        Trie p = this;
        int n = word.length();
        while (p.end < n) {
            int first = word.charAt(p.end) - 'a';
            if (p.children == null) p.children = new Trie[26];
            Trie child = p.children[first];
            if (child == null) {
                p.children[first] = new Trie(word, n, true);
                return;
            }
            int j = p.end + 1, limit = Math.min(n, child.end);
            while (j < limit && word.charAt(j) == child.sample.charAt(j))
                ++j;
            if (j == child.end) {
                p = child;
                continue;
            }
            Trie fork = new Trie(word, j, j == n);
            fork.children = new Trie[26];
            fork.children[child.sample.charAt(j) - 'a'] = child;
            if (j < n) fork.children[word.charAt(j) - 'a'] = new Trie(word, n, true);
            p.children[first] = fork;
            return;
        }
        p.terminal = true;
    }
    private boolean find(String s, boolean prefix) {
        int n = s.length();
        Trie p = this;
        while (p.end < n) {
            if (p.children == null) return false;
            int i = p.end;
            p = p.children[s.charAt(i) - 'a'];
            if (p == null) return false;
            int len = Math.min(p.end, n) - i - 1;
            if (!s.regionMatches(i + 1, p.sample, i + 1, len)) return false;
        }
        return prefix || p.end == n && p.terminal;
    }
    public boolean search(String word) {
        return find(word, false);
    }
    public boolean startsWith(String prefix) {
        return find(prefix, true);
    }
}
