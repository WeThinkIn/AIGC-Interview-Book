class Solution {
public:
    int calculate(string s) {
        vector<int> signs{1};
        int sign = 1;
        long long ans = 0;
        for (int i = 0; i < s.size();) {
            char c = s[i++];
            if (c == ' ') continue;
            if (c == '+' || c == '-')
                sign = signs.back() * (c == '+' ? 1 : -1);
            else if (c == '(')
                signs.push_back(sign);
            else if (c == ')')
                signs.pop_back();
            else {
                long long num = c - '0';
                while (i < s.size() && s[i] >= '0' && s[i] <= '9')
                    num = num * 10 + s[i++] - '0';
                ans += sign * num;
            }
        }
        return (int)ans;
    }
};
