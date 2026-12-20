class Solution {
public:
    vector<int> partitionLabels(string s) {
        int last[26] = {};
        for (int i = 0; i < s.size(); ++i)
            last[s[i] - 'a'] = i;
        vector<int> result;
        int left = 0, end = 0;
        for (int i = 0; i < s.size(); ++i) {
            end = max(end, last[s[i] - 'a']);
            if (end == i) {
                result.push_back(i - left + 1);
                left = i + 1;
            }
        }
        return result;
    }
};
