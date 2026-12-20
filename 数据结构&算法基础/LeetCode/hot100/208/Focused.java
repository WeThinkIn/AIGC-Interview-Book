class Trie {
    private static final int END = 26;
    private final Object[] root = new Object[27];

    public Trie() {}

    public void insert(String word) {
        Object[] node = root;
        int n = word.length();
        for (int i = 0; i < n; ++i) {
            int slot = word.charAt(i) - 'a';
            Object old = node[slot];
            if (old == null) {
                node[slot] = word;
                return;
            }
            if (old instanceof String) {
                String other = (String) old;
                if (word.equals(other)) return;
                // Split a leaf only as far as the first different letter.
                int j = i + 1;
                while (true) {
                    Object[] fork = new Object[27];
                    node[slot] = fork;
                    int a = j == other.length() ? END : other.charAt(j) - 'a';
                    int b = j == n ? END : word.charAt(j) - 'a';
                    if (a != b) {
                        fork[a] = other;
                        fork[b] = word;
                        return;
                    }
                    node = fork;
                    slot = a;
                    ++j;
                }
            }
            node = (Object[]) old;
        }
        node[END] = word;
    }

    private boolean find(String key, boolean prefix) {
        Object[] node = root;
        for (int i = 0; i < key.length(); ++i) {
            Object next = node[key.charAt(i) - 'a'];
            if (next == null) return false;
            if (next instanceof String) {
                String word = (String) next;
                return prefix ? word.startsWith(key) : word.equals(key);
            }
            node = (Object[]) next;
        }
        return prefix || node[END] != null;
    }

    public boolean search(String word) {
        return find(word, false);
    }
    public boolean startsWith(String prefix) {
        return find(prefix, true);
    }
}
