class Solution {
public:
    vector<int> findPermutation(string s) {
        int n = s.size();
        vector<int> ans;
        for (int i = 0; i <= n;) {
            int j = i;
            while (j < n && s[j] == 'D')
                j++;
            for (int v = j + 1; v >= i + 1; v--)
                ans.push_back(v);
            i = j + 1;
        }
        return ans;
    }
};
