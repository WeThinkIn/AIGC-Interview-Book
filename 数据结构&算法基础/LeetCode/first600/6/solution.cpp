class Solution {
public:
    string convert(string s, int numRows) {
        if (numRows == 1 || numRows >= s.size()) return s;
        int step = 2 * numRows - 2;
        string out;
        out.reserve(s.size());
        for (int r = 0; r < numRows; r++)
            for (int i = r; i < s.size(); i += step) {
                out += s[i];
                int j = i + step - 2 * r;
                if (r && r + 1 < numRows && j < s.size()) out += s[j];
            }
        return out;
    }
};
