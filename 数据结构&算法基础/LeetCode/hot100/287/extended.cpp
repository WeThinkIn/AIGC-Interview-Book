class Solution {
public:
    int findDuplicate(vector<int>& nums) {
        const long long n = nums.size() - 1;
        const long long candidate = accumulate(nums.begin(), nums.end(), 0LL) - n * (n + 1) / 2;
        if (candidate >= 1 && candidate <= n) {
            const int value = static_cast<int>(candidate);
            int hits = 0;
            for (int x : nums)
                if (x == value && ++hits == 2) return value;
        }
        int slow = nums[0], fast = nums[slow];
        while (slow != fast) {
            slow = nums[slow];
            fast = nums[nums[fast]];
        }
        int entry = 0;
        while (entry != slow) {
            entry = nums[entry];
            slow = nums[slow];
        }
        return entry;
    }
};
