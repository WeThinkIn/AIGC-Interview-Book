class Solution {
public:
    bool isAdditiveNumber(string num) {
        int n = num.size();
        auto add = [](const string& a, const string& b) {
            string t;
            int carry = 0, i = a.size(), j = b.size();
            while (i || j || carry) {
                if (i) carry += a[--i] - '0';
                if (j) carry += b[--j] - '0';
                t += char('0' + carry % 10);
                carry /= 10;
            }
            reverse(t.begin(), t.end());
            return t;
        };
        for (int i = 1; i <= n / 2; i++) {
            if (i > 1 && num[0] == '0') break;
            for (int j = i + 1; j + max(i, j - i) <= n; j++) {
                if (j > i + 1 && num[i] == '0') break;
                string a = num.substr(0, i), b = num.substr(i, j - i);
                int k = j;
                while (k < n) {
                    string c = add(a, b);
                    if (num.compare(k, c.size(), c)) break;
                    k += c.size();
                    a = move(b);
                    b = move(c);
                }
                if (k == n) return true;
            }
        }
        return false;
    }
};
