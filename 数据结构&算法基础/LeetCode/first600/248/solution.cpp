class Solution {
    int countUp(const string& s, bool include) {
        int n = s.size(), ans = 0, ways = 4;
        for (int i = 1; i < n; i++) {
            if (i == 1)
                ans += 3;
            else {
                ans += ways * (i % 2 ? 3 : 1);
                if (i % 2) ways *= 5;
            }
        }
        int h = (n + 1) / 2;
        vector<string> options(h, "01689");
        options[0] = "1689";
        if (n % 2) options.back() = "018";
        int tail = 1;
        for (auto& v : options)
            tail *= v.size();
        for (int i = 0; i < h; i++) {
            auto& v = options[i];
            tail /= v.size();
            for (char c : v)
                if (c < s[i]) ans += tail;
            if (v.find(s[i]) == string::npos) return ans;
        }
        string x = s.substr(0, h);
        for (int i = n / 2 - 1; i >= 0; i--)
            x += "01----9-86"[s[i] - '0'];
        return ans + (x < s || (include && x == s));
    }

public:
    int strobogrammaticInRange(string low, string high) {
        return countUp(high, true) - countUp(low, false);
    }
};
