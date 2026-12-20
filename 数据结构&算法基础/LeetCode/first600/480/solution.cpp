class Solution {
public:
    vector<double> medianSlidingWindow(vector<int>& nums, int k) {
        using Item = pair<int, int>;
        set<Item> lo, hi;
        vector<double> out;
        for (int i = 0; i < nums.size(); i++) {
            Item v = {nums[i], i};
            if (lo.empty() || v <= *lo.rbegin())
                lo.insert(v);
            else
                hi.insert(v);
            if (i >= k) {
                Item old = {nums[i - k], i - k};
                if (!lo.erase(old)) hi.erase(old);
            }
            while (lo.size() > hi.size() + 1) {
                hi.insert(*lo.rbegin());
                lo.erase(prev(lo.end()));
            }
            while (lo.size() < hi.size()) {
                lo.insert(*hi.begin());
                hi.erase(hi.begin());
            }
            if (i >= k - 1) {
                double a = lo.rbegin()->first;
                out.push_back(k % 2 ? a : (a + hi.begin()->first) / 2);
            }
        }
        return out;
    }
};
