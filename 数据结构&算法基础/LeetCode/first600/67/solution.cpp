class Solution {
public:
    string addBinary(string a, string b) {
        int i = int(a.size()) - 1, j = int(b.size()) - 1, carry = 0;
        string out;
        while (i >= 0 || j >= 0 || carry) {
            if (i >= 0) carry += a[i--] - '0';
            if (j >= 0) carry += b[j--] - '0';
            out += char('0' + (carry & 1));
            carry >>= 1;
        }
        reverse(out.begin(), out.end());
        return out;
    }
};
