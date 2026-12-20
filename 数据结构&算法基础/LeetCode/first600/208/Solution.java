class Trie {
    private Trie[] child = new Trie[26];
    private boolean terminal;
    public Trie() {}
    public void insert(String word) {
        Trie p = this;
        for (int i = 0; i < word.length(); i++) {
            int c = word.charAt(i) - 'a';
            if (p.child[c] == null)
                p.child[c] = new Trie();
            p = p.child[c];
        }
        p.terminal = true;
    }
    private Trie lookup(String s) {
        Trie p = this;
        for (int i = 0; i < s.length() && p != null; i++) p = p.child[s.charAt(i) - 'a'];
        return p;
    }
    public boolean search(String word) {
        Trie p = lookup(word);
        return p != null && p.terminal;
    }
    public boolean startsWith(String prefix) {
        return lookup(prefix) != null;
    }
}
