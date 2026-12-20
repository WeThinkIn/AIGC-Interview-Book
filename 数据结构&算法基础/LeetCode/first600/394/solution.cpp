class Solution {
public:
    string decodeString(string s) {
        vector<pair<string, int>> frames;
        int times = 0;
        string cur;
        for (char c : s) {
            if (isdigit(c))
                times = times * 10 + c - '0';
            else if (c == '[') {
                frames.emplace_back(move(cur), times);
                cur.clear();
                times = 0;
            } else if (c == ']') {
                auto& [before, k] = frames.back();
                before.reserve(before.size() + k * cur.size());
                while (k--) before += cur;
                cur = move(before);
                frames.pop_back();
            } else
                cur += c;
        }
        return cur;
    }
};
