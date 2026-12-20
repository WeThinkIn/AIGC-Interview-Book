class Solution {
public:
    int findLUSlength(vector<string>& strs) {
        int best = -1;
        for (int i = 0; i < strs.size(); i++) {
            auto& s = strs[i];
            if ((int)s.size() <= best) continue;
            bool ok = true;
            for (int j = 0; j < strs.size(); j++) {
                if (i == j || strs[j].size() < s.size()) continue;
                int p = 0;
                for (char c : strs[j])
                    if (p < s.size() && c == s[p]) p++;
                if (p == s.size()) {
                    ok = false;
                    break;
                }
            }
            if (ok) best = s.size();
        }
        return best;
    }
};
