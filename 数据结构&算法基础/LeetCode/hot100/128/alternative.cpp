class Solution {
public:
    int longestConsecutive(vector<int>& nums) {
        if (nums.empty()) return 0;
        vector<int> buffer(nums.size());
        for (int shift = 0; shift < 32; shift += 8) {
            int start[256] = {};
            auto key = [&](int x) {
                return ((static_cast<unsigned>(x) ^ 0x80000000u) >> shift) & 255u;
            };
            for (int v : nums)
                ++start[key(v)];
            int total = 0;
            for (int& c : start) {
                int f = c;
                c = total;
                total += f;
            }
            for (int v : nums)
                buffer[start[key(v)]++] = v;
            nums.swap(buffer);
        }
        int best = 1, run = 1;
        for (size_t i = 1; i < nums.size(); ++i) {
            if (nums[i] == nums[i - 1]) continue;
            if ((long long)nums[i] - nums[i - 1] == 1)
                ++run;
            else
                run = 1;
            best = max(best, run);
        }
        return best;
    }
};
