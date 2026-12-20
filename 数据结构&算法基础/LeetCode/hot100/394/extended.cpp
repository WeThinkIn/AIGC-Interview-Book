class Solution {
    size_t expandedSize(const string& s) {
        vector<pair<size_t, int>> levels;
        size_t length = 0;
        int repeat = 0;
        for (char c : s) {
            if (c >= '0' && c <= '9')
                repeat = repeat * 10 + c - '0';
            else if (c == '[') {
                levels.emplace_back(length, repeat);
                repeat = 0;
                length = 0;
            } else if (c == ']') {
                auto t = levels.back();
                levels.pop_back();
                length = t.first + t.second * length;
            } else
                ++length;
        }
        return length;
    }

public:
    string decodeString(string s) {
        string result(expandedSize(s), char(0));
        vector<pair<size_t, int>> levels;
        size_t pos = 0;
        int repeat = 0;
        for (char c : s) {
            if (c >= '0' && c <= '9')
                repeat = repeat * 10 + c - '0';
            else if (c == '[') {
                levels.emplace_back(pos, repeat);
                repeat = 0;
            } else if (c == ']') {
                auto [start, k] = levels.back();
                levels.pop_back();
                size_t end = start + (pos - start) * k;
                while (pos < end) {
                    size_t width = min(pos - start, end - pos);
                    copy_n(result.data() + start, width, result.data() + pos);
                    pos += width;
                }
            } else
                result[pos++] = c;
        }
        return result;
    }
};
