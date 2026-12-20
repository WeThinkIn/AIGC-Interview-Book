class Solution {
public:
    int totalHammingDistance(vector<int>& nums) {
        int ans = 0;
        for (int i = 0; i < 31; i++) {
            int c = 0;
            for (int x : nums)
                c += (x >> i) & 1;
            ans += c * ((int)nums.size() - c);
        }
        return ans;
    }
};
