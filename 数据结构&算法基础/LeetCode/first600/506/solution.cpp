class Solution {
public:
    vector<string> findRelativeRanks(vector<int>& score) {
        int n = score.size();
        vector<int> idx(n);
        iota(idx.begin(), idx.end(), 0);
        sort(idx.begin(), idx.end(), [&](int a, int b) { return score[a] > score[b]; });
        vector<string> out(n);
        string medal[] = {"Gold Medal", "Silver Medal", "Bronze Medal"};
        for (int i = 0; i < n; i++)
            out[idx[i]] = i < 3 ? medal[i] : to_string(i + 1);
        return out;
    }
};
