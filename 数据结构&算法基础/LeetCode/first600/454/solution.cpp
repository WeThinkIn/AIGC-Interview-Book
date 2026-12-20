class Solution {
public:
    int fourSumCount(vector<int>& nums1, vector<int>& nums2, vector<int>& nums3,
                     vector<int>& nums4) {
        unordered_map<int, int> count;
        count.reserve(nums1.size() * nums2.size());
        for (int a : nums1)
            for (int b : nums2)
                count[a + b]++;
        int ans = 0;
        for (int c : nums3)
            for (int d : nums4) {
                auto it = count.find(-c - d);
                if (it != count.end()) ans += it->second;
            }
        return ans;
    }
};
