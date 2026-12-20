class Solution {
public:
    bool validUtf8(vector<int>& data) {
        int left = 0;
        for (int x : data) {
            if (left > 0) {
                if ((x >> 6) != 2) return false;
                left--;
            } else if (x < 128)
                continue;
            else if ((x >> 5) == 6)
                left = 1;
            else if ((x >> 4) == 14)
                left = 2;
            else if ((x >> 3) == 30)
                left = 3;
            else
                return false;
        }
        return left == 0;
    }
};
