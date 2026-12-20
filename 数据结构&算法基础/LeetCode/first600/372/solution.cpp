class Solution {
    int power(int x, int n) {
        int ans = 1;
        while (n > 0) {
            if ((n & 1) != 0) ans = ans * x % 1337;
            x = x * x % 1337;
            n >>= 1;
        }
        return ans;
    }

public:
    int superPow(int a, vector<int>& b) {
        a %= 1337;
        int ans = 1;
        for (int d : b)
            ans = power(ans, 10) * power(a, d) % 1337;
        return ans;
    }
};
