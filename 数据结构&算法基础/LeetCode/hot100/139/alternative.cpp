class Solution {
public:
    bool wordBreak(string s, vector<string>& wordDict) {
        struct Node {
            int next[26]{};
            bool word = false;
        };
        vector<Node> trie(1);
        for (const string& w : wordDict) {
            int p = 0;
            for (char c : w) {
                int i = c - 'a';
                if (!trie[p].next[i]) {
                    trie[p].next[i] = trie.size();
                    trie.emplace_back();
                }
                p = trie[p].next[i];
            }
            trie[p].word = true;
        }
        vector<char> ok(s.size() + 1);
        ok[0] = 1;
        for (int i = 0; i < s.size(); i++)
            if (ok[i]) {
                int p = 0;
                for (int j = i; j < s.size(); j++) {
                    p = trie[p].next[s[j] - 'a'];
                    if (!p) break;
                    if (trie[p].word) ok[j + 1] = 1;
                }
                if (ok.back()) return true;
            }
        return ok.back();
    }
};
