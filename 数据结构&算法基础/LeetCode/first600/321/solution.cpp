class Solution {
public:
    vector<int> maxNumber(vector<int>& nums1, vector<int>& nums2, int k) {
        auto pick = [](const vector<int>& a, int count) {
            vector<int> out;
            int discard = a.size() - count;
            for (int x : a) {
                while (discard && !out.empty() && out.back() < x) {
                    out.pop_back();
                    --discard;
                }
                if (out.size() < count)
                    out.push_back(x);
                else
                    --discard;
            }
            return out;
        };
        vector<int> ans;
        for (int c = max(0, k - (int)nums2.size()); c <= min(k, (int)nums1.size()); c++) {
            auto a = pick(nums1, c), b = pick(nums2, k - c);
            auto i = a.begin(), j = b.begin();
            vector<int> res;
            res.reserve(k);
            while (i != a.end() || j != b.end()) {
                if (lexicographical_compare(i, a.end(), j, b.end()))
                    res.push_back(*j++);
                else
                    res.push_back(*i++);
            }
            if (res > ans) ans = move(res);
        }
        return ans;
    }
};
