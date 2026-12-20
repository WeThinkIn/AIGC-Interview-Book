class WordDictionary {
    private static class Node {
        Node[] child = new Node[26];
        boolean end;
    }
    private final Node root = new Node();
    public void addWord(String word) {
        Node p = root;
        for (int i = 0; i < word.length(); i++) {
            int k = word.charAt(i) - 'a';
            if (p.child[k] == null) p.child[k] = new Node();
            p = p.child[k];
        }
        p.end = true;
    }
    private boolean matches(Node p, String word, int i) {
        for (; i < word.length(); i++) {
            char c = word.charAt(i);
            if (c == '.') {
                for (Node t : p.child)
                    if (t != null && matches(t, word, i + 1)) return true;
                return false;
            }
            p = p.child[c - 'a'];
            if (p == null) return false;
        }
        return p.end;
    }
    public boolean search(String word) {
        return matches(root, word, 0);
    }
}
