class Solution {
public:
    string fractionAddition(string expression) {
        int a = 0, b = 1, i = 0, n = expression.size();
        while (i < n) {
            int sign = 1;
            if (expression[i] == '-' || expression[i] == '+')
                sign = expression[i++] == '-' ? -1 : 1;
            int x = 0, y = 0;
            while (expression[i] != '/')
                x = x * 10 + expression[i++] - '0';
            i++;
            while (i < n && isdigit(expression[i]))
                y = y * 10 + expression[i++] - '0';
            a = a * y + sign * x * b;
            b *= y;
            int g = gcd(abs(a), b);
            a /= g;
            b /= g;
        }
        return to_string(a) + "/" + to_string(b);
    }
};
