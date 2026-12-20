class Solution {
public:
    int subarraySum(vector<int>& nums, int k) {
        int size = 4;
        while (size < 2 * (nums.size() + 1))
            size *= 2;
        vector<pair<int, int>> table(size);
        auto get = [&](int key) -> int& {
            unsigned h = (unsigned)key * 2654435769u;
            int pos = (h ^ (h >> 16)) & (size - 1);
            while (table[pos].second && table[pos].first != key)
                pos = (pos + 1) & (size - 1);
            table[pos].first = key;
            return table[pos].second;
        };
        int sum = 0, ans = 0;
        get(0) = 1;
        for (int x : nums) {
            sum += x;
            ans += get(sum - k);
            ++get(sum);
        }
        return ans;
    }
};
