class Solution {
public:
    bool containsNearbyAlmostDuplicate(vector<int>& nums, int indexDiff, int valueDiff) {
        long long w = (long long)valueDiff + 1, base = INT_MIN;
        unordered_map<long long, long long> buckets;
        for (int i = 0; i < nums.size(); i++) {
            if (i > indexDiff) buckets.erase((nums[i - indexDiff - 1] - base) / w);
            long long x = nums[i], b = (x - base) / w;
            for (long long v = b - 1; v <= b + 1; v++) {
                auto p = buckets.find(v);
                if (p != buckets.end() && abs(p->second - x) < w) return true;
            }
            buckets[b] = x;
        }
        return false;
    }
};
