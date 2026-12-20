class Solution {
public:
    int maxEnvelopes(vector<vector<int>>& envelopes) {
        sort(envelopes.begin(), envelopes.end(),
             [](const auto& a, const auto& b) { return a[0] != b[0] ? a[0] < b[0] : a[1] > b[1]; });
        vector<int> tail;
        for (auto& e : envelopes) {
            auto p = lower_bound(tail.begin(), tail.end(), e[1]);
            if (p == tail.end())
                tail.push_back(e[1]);
            else
                *p = e[1];
        }
        return tail.size();
    }
};
