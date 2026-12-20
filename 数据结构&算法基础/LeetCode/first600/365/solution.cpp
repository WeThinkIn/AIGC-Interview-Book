class Solution {
public:
    bool canMeasureWater(int x, int y, int target) {
        if (target == 0) return true;
        if ((long long)x + y < target) return false;
        while (y != 0) {
            int t = x % y;
            x = y;
            y = t;
        }
        return x != 0 && target % x == 0;
    }
};
