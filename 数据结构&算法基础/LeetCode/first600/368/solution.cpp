class Solution {
public:
    vector<int> largestDivisibleSubset(vector<int>& nums) {
        sort(nums.begin(), nums.end());
        int n = nums.size();
        vector<int> len(n), parent(n), ans;
        int last = 0;
        for (int i = 0; i < n; i++) {
            len[i] = 1;
            parent[i] = -1;
            for (int j = i - 1; j >= 0; j--)
                if (len[j] + 1 > len[i] && nums[i] % nums[j] == 0) {
                    len[i] = len[j] + 1;
                    parent[i] = j;
                }
            if (len[i] > len[last]) last = i;
        }
        for (int p = last; p >= 0; p = parent[p])
            ans.push_back(nums[p]);
        return ans;
    }
};
