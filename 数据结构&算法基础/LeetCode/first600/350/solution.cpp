class Solution {
public:
    vector<int> intersect(vector<int>& nums1, vector<int>& nums2) {
        int count[1001] = {};
        for (int x : nums1)
            count[x]++;
        vector<int> ans;
        for (int x : nums2)
            if (count[x] > 0) {
                count[x]--;
                ans.push_back(x);
            }
        return ans;
    }
};
