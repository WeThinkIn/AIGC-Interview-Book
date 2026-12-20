class Solution {
public:
    vector<int> findAnagrams(string s, string p) {
        int n = s.size(), m = p.size();
        vector<int> answer;
        int left[26] = {};
        for (char c : p)
            left[c - 'a']++;
        int start = 0;
        for (int i = 0; i < n; i++) {
            int c = s[i] - 'a';
            left[c]--;
            while (left[c] < 0)
                left[s[start++] - 'a']++;
            if (i - start + 1 == m) answer.push_back(start);
        }
        return answer;
    }
};
