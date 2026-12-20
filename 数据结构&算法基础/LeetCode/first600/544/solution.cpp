class Solution {
public:
    string findContestMatch(int n) {
        vector<string> a;
        for (int i = 1; i <= n; i++)
            a.push_back(to_string(i));
        while (n > 1) {
            for (int i = 0; i < n / 2; i++)
                a[i] = "(" + a[i] + "," + a[n - 1 - i] + ")";
            n /= 2;
            a.resize(n);
        }
        return a[0];
    }
};
