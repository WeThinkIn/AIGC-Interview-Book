class Solution {
public:
    string convertToBase7(int num) {
        int x = abs(num);
        string ans;
        do {
            ans += char('0' + x % 7);
            x /= 7;
        } while (x);
        if (num < 0) ans += '-';
        reverse(ans.begin(), ans.end());
        return ans;
    }
};
