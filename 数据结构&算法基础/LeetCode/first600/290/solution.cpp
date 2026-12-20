class Solution {
public:
    bool wordPattern(string pattern, string s) {
        int pos[26] = {};
        unordered_map<string_view, int> prev;
        size_t start = 0;
        for (int i = 0; i < pattern.size(); i++) {
            if (start >= s.size()) return false;
            auto end = s.find(' ', start);
            if (end == string::npos) end = s.size();
            string_view word(s.data() + start, end - start);
            int& a = pos[pattern[i] - 'a'];
            int& b = prev[word];
            if (a != b) return false;
            a = b = i + 1;
            start = end + 1;
        }
        return start > s.size();
    }
};
