class Solution {
public:
    string getPermutation(int n, int k) {
        string nums = "123456789", out;
        int f = 1;
        for (int i = 2; i <= n; i++) f *= i;
        --k;
        for (int i = n; i > 0; i--) {
            f /= i;
            out += nums[k / f];
            nums.erase(k / f, 1);
            k %= f;
        }
        return out;
    }
};
