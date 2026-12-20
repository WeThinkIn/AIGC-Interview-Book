class Solution {
public:
    void nextPermutation(vector<int>& nums) {
        auto first = nums.end() - 1;
        while (first != nums.begin() && *(first - 1) >= *first)
            --first;
        reverse(first, nums.end());
        if (first != nums.begin()) {
            auto pivot = first - 1;
            auto p = upper_bound(first, nums.end(), *pivot);
            iter_swap(pivot, p);
        }
    }
};
