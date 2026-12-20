class Solution {
public:
    string alienOrder(vector<string>& words) {
        bool seen[26] = {}, g[26][26] = {};
        int in[26] = {}, count = 0;
        for (auto& w : words)
            for (char c : w)
                seen[c - 'a'] = true;
        for (int i = 1; i < words.size(); i++) {
            auto& a = words[i - 1];
            auto& b = words[i];
            int j = 0;
            while (j < a.size() && j < b.size() && a[j] == b[j])
                j++;
            if (j == b.size() && a.size() > b.size()) return "";
            if (j == a.size() || j == b.size()) continue;
            int x = a[j] - 'a', y = b[j] - 'a';
            if (!g[x][y]) {
                g[x][y] = true;
                in[y]++;
            }
        }
        string q;
        for (int i = 0; i < 26; i++)
            if (seen[i]) {
                count++;
                if (!in[i]) q += 'a' + i;
            }
        for (int h = 0; h < q.size(); h++)
            for (int i = 0; i < 26; i++)
                if (g[q[h] - 'a'][i] && !--in[i]) q += 'a' + i;
        return q.size() == count ? q : "";
    }
};
