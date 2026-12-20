class Solution {
public:
    vector<int> partitionLabels(string s) {
        vector<int> ans;
        int last[26] = {};
        for (int i = int(s.size()) - 1; i >= 0; --i) {
            int c = s[i] - 'a';
            if (!last[c]) last[c] = i + 1;
        }
        int i = 0;
        while (i < s.size()) {
            int start = i, limit = last[s[i++] - 'a'];
            while (i < limit) {
                limit = max(limit, last[s[i] - 'a']);
                ++i;
            }
            ans.push_back(i - start);
        }
        return ans;
    }
};
