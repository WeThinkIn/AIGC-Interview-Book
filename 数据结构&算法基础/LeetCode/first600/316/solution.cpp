class Solution {
public:
    string removeDuplicateLetters(string s) {
        int rem[26] = {};
        bool seen[26] = {};
        string ans;
        for (char c : s)
            rem[c - 'a']++;
        for (char c : s) {
            rem[c - 'a']--;
            if (seen[c - 'a']) continue;
            while (!ans.empty() && ans.back() > c && rem[ans.back() - 'a']) {
                seen[ans.back() - 'a'] = false;
                ans.pop_back();
            }
            ans += c;
            seen[c - 'a'] = true;
        }
        return ans;
    }
};
