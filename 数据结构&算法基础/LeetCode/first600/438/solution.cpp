class Solution {
public:
    vector<int> findAnagrams(string s, string p) {
        vector<int> ans;
        int diff[26] = {}, left = p.size();
        for (char c : p) diff[c - 'a']++;
        for (int i = 0; i < s.size(); i++) {
            if (diff[s[i] - 'a']-- > 0) --left;
            if (i >= p.size() && ++diff[s[i - p.size()] - 'a'] > 0) left++;
            if (!left) ans.push_back(i + 1 - p.size());
        }
        return ans;
    }
};
