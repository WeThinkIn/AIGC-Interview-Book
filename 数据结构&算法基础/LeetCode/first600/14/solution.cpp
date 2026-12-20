class Solution {
public:
    string longestCommonPrefix(vector<string>& strs) {
        const auto& first = strs[0];
        int k = first.size();
        for (int i = 1; i < strs.size() && k; i++) {
            int j = 0;
            while (j < k && j < strs[i].size() && first[j] == strs[i][j]) ++j;
            k = j;
        }
        return first.substr(0, k);
    }
};
