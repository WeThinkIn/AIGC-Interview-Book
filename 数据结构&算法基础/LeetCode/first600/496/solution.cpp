class Solution {
public:
    vector<int> nextGreaterElement(vector<int>& nums1, vector<int>& nums2) {
        unordered_map<int, int> next;
        vector<int> st;
        for (auto it = nums2.rbegin(); it != nums2.rend(); it++) {
            while (!st.empty() && st.back() <= *it)
                st.pop_back();
            next[*it] = st.empty() ? -1 : st.back();
            st.push_back(*it);
        }
        vector<int> ans;
        for (int x : nums1)
            ans.push_back(next[x]);
        return ans;
    }
};
