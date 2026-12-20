class Solution {
public:
    string fractionToDecimal(int numerator, int denominator) {
        if (!numerator) return "0";
        long long a = abs((long long)numerator), b = abs((long long)denominator);
        string ans = (numerator < 0) != (denominator < 0) ? "-" : "";
        ans += to_string(a / b);
        a %= b;
        if (!a) return ans;
        ans += '.';
        unordered_map<long long, int> pos;
        while (a && !pos.count(a)) {
            pos[a] = ans.size();
            a *= 10;
            ans += char('0' + a / b);
            a %= b;
        }
        if (a) {
            ans.insert(pos[a], "(");
            ans += ')';
        }
        return ans;
    }
};
