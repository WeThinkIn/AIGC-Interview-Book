class Solution {
public:
    vector<vector<int>> combine(int n, int k) {
        vector<vector<int>> out;
        vector<int> a(k);
        iota(a.begin(), a.end(), 1);
        while (true) {
            out.push_back(a);
            int i = k - 1;
            while (i >= 0 && a[i] == n - k + 1 + i) --i;
            if (i < 0) break;
            ++a[i];
            for (int j = i + 1; j < k; j++) a[j] = a[j - 1] + 1;
        }
        return out;
    }
};
