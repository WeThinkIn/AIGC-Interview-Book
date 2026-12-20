class Solution {
public:
    vector<int> lexicalOrder(int n) {
        vector<int> out;
        out.reserve(n);
        int x = 1;
        for (int i = 0; i < n; i++) {
            out.push_back(x);
            if (x <= n / 10)
                x *= 10;
            else {
                while (x % 10 == 9 || x >= n)
                    x /= 10;
                x++;
            }
        }
        return out;
    }
};
