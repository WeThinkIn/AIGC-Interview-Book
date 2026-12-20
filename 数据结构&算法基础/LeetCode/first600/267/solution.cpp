class Solution {
public:
    vector<string> generatePalindromes(string s) {
        int cnt[128] = {};
        for (char c : s)
            cnt[c]++;
        string half, mid;
        for (int i = 0; i < 128; i++) {
            if (cnt[i] % 2) mid += (char)i;
            half.append(cnt[i] / 2, (char)i);
        }
        if (mid.size() > 1) return {};
        vector<string> out;
        do {
            out.push_back(half + mid + string(half.rbegin(), half.rend()));
        } while (next_permutation(half.begin(), half.end()));
        return out;
    }
};
