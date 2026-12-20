class Solution {
public:
    vector<vector<int>> permute(vector<int>& nums) {
        vector<vector<int>> out;
        vector<int> path;
        path.reserve(nums.size());
        auto visit = [&](auto&& self, unsigned available) -> void {
            if (!available) {
                out.push_back(path);
                return;
            }
            for (unsigned bits = available; bits; bits &= bits - 1) {
                unsigned bit = bits & -bits;
                path.push_back(nums[__builtin_ctz(bit)]);
                self(self, available ^ bit);
                path.pop_back();
            }
        };
        visit(visit, (1u << nums.size()) - 1);
        return out;
    }
};
