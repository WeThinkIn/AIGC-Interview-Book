class Solution {
public:
    int thirdMax(vector<int>& nums) {
        long long empty = (long long)INT_MIN - 1, a = empty, b = empty, c = empty;
        for (int x : nums) {
            if (x == a || x == b || x == c) continue;
            if (x > a) {
                c = b;
                b = a;
                a = x;
            } else if (x > b) {
                c = b;
                b = x;
            } else if (x > c)
                c = x;
        }
        return (int)(c == empty ? a : c);
    }
};
