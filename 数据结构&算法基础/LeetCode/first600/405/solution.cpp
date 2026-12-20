class Solution {
public:
    string toHex(int num) {
        unsigned x = num;
        string out;
        do {
            out += "0123456789abcdef"[x & 15];
            x >>= 4;
        } while (x);
        reverse(out.begin(), out.end());
        return out;
    }
};
