class Trie {
    struct Entry {
        array<int, 26> child{};
        bool terminal = false;
    };
    vector<Entry> nodes;
    int lookup(const string& s) const {
        int p = 0;
        for (char c : s) {
            p = nodes[p].child[c - 'a'];
            if (!p) return -1;
        }
        return p;
    }

public:
    Trie() : nodes(1) {}
    void insert(string word) {
        int p = 0;
        for (char c : word) {
            int id = c - 'a';
            if (!nodes[p].child[id]) {
                nodes[p].child[id] = nodes.size();
                nodes.emplace_back();
            }
            p = nodes[p].child[id];
        }
        nodes[p].terminal = true;
    }
    bool search(string word) {
        int p = lookup(word);
        return p >= 0 && nodes[p].terminal;
    }
    bool startsWith(string prefix) { return lookup(prefix) >= 0; }
};
