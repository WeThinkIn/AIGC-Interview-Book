class WordDictionary {
    struct Node {
        int next[26] = {};
        bool end = false;
    };
    vector<Node> nodes{Node{}};
    bool matches(int p, const string& word, int i) {
        for (; i < word.size(); i++) {
            if (word[i] == '.') {
                for (int child : nodes[p].next)
                    if (child && matches(child, word, i + 1)) return true;
                return false;
            }
            p = nodes[p].next[word[i] - 'a'];
            if (!p) return false;
        }
        return nodes[p].end;
    }

public:
    void addWord(string word) {
        int p = 0;
        for (char c : word) {
            int k = c - 'a';
            if (!nodes[p].next[k]) {
                nodes[p].next[k] = nodes.size();
                nodes.emplace_back();
            }
            p = nodes[p].next[k];
        }
        nodes[p].end = true;
    }
    bool search(string word) {
        return matches(0, word, 0);
    }
};
