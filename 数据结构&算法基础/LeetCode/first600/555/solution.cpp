class Solution {
public:
    string splitLoopedString(vector<string>& strs) {
        string all;
        for (auto& s : strs)
            all += max(s, string(s.rbegin(), s.rend()));
        char high = *max_element(all.begin(), all.end());
        int offset = 0;
        string best;
        for (auto s : strs) {
            string mid = all.substr(offset + s.size()) + all.substr(0, offset);
            for (int pass = 0; pass < 2; pass++) {
                for (int i = 0; i < s.size(); i++)
                    if (s[i] == high) best = max(best, s.substr(i) + mid + s.substr(0, i));
                reverse(s.begin(), s.end());
            }
            offset += s.size();
        }
        return best;
    }
};
