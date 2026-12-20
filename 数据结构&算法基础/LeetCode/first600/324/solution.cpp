class Solution {
public:
    void wiggleSort(vector<int>& nums) {
        int n = nums.size();
        nth_element(nums.begin(), nums.begin() + n / 2, nums.end());
        int pivot = nums[n / 2];
        auto at = [&](int i) -> int& { return nums[(2 * i + 1) % (n | 1)]; };
        int i = 0, l = 0, r = n - 1;
        while (i <= r) {
            if (at(i) > pivot)
                swap(at(i++), at(l++));
            else if (at(i) < pivot)
                swap(at(i), at(r--));
            else
                i++;
        }
    }
};
