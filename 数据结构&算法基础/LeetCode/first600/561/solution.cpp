class Solution {
public:
    int arrayPairSum(vector<int>& nums) {
        int count[20001] = {};
        for (int x : nums)
            ++count[x + 10000];
        int ans = 0, skip = 0;
        for (int i = 0; i <= 20000; i++) {
            int c = count[i];
            ans += ((c + 1 - skip) / 2) * (i - 10000);
            skip = (skip + c) & 1;
        }
        return ans;
    }
};
