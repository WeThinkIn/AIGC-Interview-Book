class Solution {
public:
    vector<vector<int>> kSmallestPairs(vector<int>& nums1, vector<int>& nums2, int k) {
        using Entry = array<int, 3>;
        priority_queue<Entry, vector<Entry>, greater<Entry>> pq;
        for (int i = 0; i < nums1.size() && i < k; i++)
            pq.push({nums1[i] + nums2[0], i, 0});
        vector<vector<int>> out;
        while (!pq.empty() && k-- > 0) {
            auto [sum, i, j] = pq.top();
            pq.pop();
            out.push_back({nums1[i], nums2[j]});
            if (++j < nums2.size()) pq.push({nums1[i] + nums2[j], i, j});
        }
        return out;
    }
};
