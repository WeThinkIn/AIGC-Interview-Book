class Solution {
public:
    string rearrangeString(string s, int k) {
        if (k <= 1) return s;
        int cnt[26] = {}, release[26] = {}, n = s.size();
        for (char c : s)
            cnt[c - 'a']++;
        for (int i = 0; i < n; i++) {
            int pick = -1;
            for (int j = 0; j < 26; j++)
                if (cnt[j] > 0 && release[j] <= i && (pick < 0 || cnt[j] > cnt[pick])) pick = j;
            if (pick < 0) return "";
            cnt[pick]--;
            release[pick] = i + k;
            s[i] = (char)('a' + pick);
        }
        return s;
    }
};
