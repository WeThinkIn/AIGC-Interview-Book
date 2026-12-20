class Solution {
public:
    string multiply(string num1, string num2) {
        if (num1 == "0" || num2 == "0") return "0";
        int m = num1.size(), n = num2.size();
        vector<int> digits(m + n);
        for (int i = m - 1; i >= 0; i--)
            for (int j = n - 1; j >= 0; j--) {
                int p = i + j + 1;
                int v = (num1[i] - '0') * (num2[j] - '0') + digits[p];
                digits[p] = v % 10;
                digits[p - 1] += v / 10;
            }
        string out;
        for (int i = !digits[0]; i < m + n; i++) out += char('0' + digits[i]);
        return out;
    }
};
