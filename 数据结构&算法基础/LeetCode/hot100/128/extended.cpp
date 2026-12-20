class Solution {
public:
    int longestConsecutive(vector<int>& nums) {
        if (nums.empty()) return 0;
        auto bounds = minmax_element(nums.begin(), nums.end());
        int low = *bounds.first, high = *bounds.second;
        long long span = (long long)high - low + 1;
        int best = 0;
        if (span <= 8LL * nums.size()) {
            vector<unsigned char> seen(span);
            for (int x : nums)
                seen[x - low] = 1;
            int run = 0;
            for (auto flag : seen) {
                run = flag ? run + 1 : 0;
                best = max(best, run);
            }
            return best;
        }
        unordered_set<int> present;
        present.reserve(nums.size());
        present.insert(nums.begin(), nums.end());
        for (int x : present) {
            if (x != low && present.count(x - 1)) continue;
            int y = x;
            while (y < high && present.count(y + 1))
                ++y;
            best = max(best, y - x + 1);
        }
        return best;
    }
};
