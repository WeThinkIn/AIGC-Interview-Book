class Solution {
public:
    string addStrings(string num1, string num2) {
        int i = num1.size(), j = num2.size(), carry = 0;
        string out;
        while (i || j || carry) {
            if (i) carry += num1[--i] - '0';
            if (j) carry += num2[--j] - '0';
            out += char('0' + carry % 10);
            carry /= 10;
        }
        reverse(out.begin(), out.end());
        return out;
    }
};
