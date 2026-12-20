class Trie {
    private Trie[] edges;
    private boolean wordEnd;
    public Trie() {}
    public void insert(String word) {
        Trie node = this;
        for (int i = 0; i < word.length(); ++i) {
            int c = word.charAt(i) - 'a';
            if (node.edges == null) node.edges = new Trie[26];
            if (node.edges[c] == null) node.edges[c] = new Trie();
            node = node.edges[c];
        }
        node.wordEnd = true;
    }
    private boolean matches(String word, boolean exact) {
        Trie node = this;
        for (int i = 0; i < word.length(); i++) {
            if (node.edges == null) return false;
            node = node.edges[word.charAt(i) - 'a'];
            if (node == null) return false;
        }
        return !exact || node.wordEnd;
    }
    public boolean search(String word) {
        return matches(word, true);
    }
    public boolean startsWith(String prefix) {
        return matches(prefix, false);
    }
}
