class Solution {
public:
    int findPairs(vector<int>& nums, int k) {
        unordered_map<int, int> freq;
        for (int x : nums)
            ++freq[x];
        int ans = 0;
        for (auto [x, c] : freq)
            if (k == 0 ? c >= 2 : freq.count(x + k) != 0) ans++;
        return ans;
    }
};
