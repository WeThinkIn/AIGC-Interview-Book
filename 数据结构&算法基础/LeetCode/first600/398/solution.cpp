class Solution {
    unordered_map<int, vector<int>> pos;
    mt19937 rng{random_device{}()};

public:
    Solution(vector<int>& nums) {
        for (int i = 0; i < nums.size(); i++)
            pos[nums[i]].push_back(i);
    }
    int pick(int target) {
        const auto& v = pos.at(target);
        return v[uniform_int_distribution<int>(0, v.size() - 1)(rng)];
    }
};
