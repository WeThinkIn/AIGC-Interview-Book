class NumArray {
    vector<int> values, bit;
    int prefix(int i) {
        int s = 0;
        for (; i; i -= i & -i)
            s += bit[i];
        return s;
    }

public:
    NumArray(vector<int>& nums) : values(nums), bit(nums.size() + 1) {
        for (int i = 1; i < bit.size(); i++) {
            bit[i] += nums[i - 1];
            int p = i + (i & -i);
            if (p < bit.size()) bit[p] += bit[i];
        }
    }
    void update(int index, int val) {
        int delta = val - values[index];
        values[index] = val;
        for (int i = index + 1; i < bit.size(); i += i & -i)
            bit[i] += delta;
    }
    int sumRange(int left, int right) {
        return prefix(right + 1) - prefix(left);
    }
};
