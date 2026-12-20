class Trie {
    struct Node {
        int first = 0, next = 0;
        char ch = 0;
        bool terminal = false;
    };
    vector<Node> nodes;
    int child(int p, char c) const {
        int id = nodes[p].first;
        while (id && nodes[id].ch != c)
            id = nodes[id].next;
        return id;
    }
    int find(const string& s) const {
        int p = 0;
        for (char c : s) {
            p = child(p, c);
            if (!p) return -1;
        }
        return p;
    }

public:
    Trie() : nodes(1) {}
    void insert(string word) {
        int p = 0;
        for (char c : word) {
            int x = child(p, c);
            if (!x) {
                x = nodes.size();
                nodes.push_back({0, nodes[p].first, c, false});
                nodes[p].first = x;
            }
            p = x;
        }
        nodes[p].terminal = true;
    }
    bool search(string word) {
        int p = find(word);
        return p >= 0 && nodes[p].terminal;
    }
    bool startsWith(string prefix) {
        return find(prefix) >= 0;
    }
};
