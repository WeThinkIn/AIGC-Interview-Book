class Solution {
public:
    string simplifyPath(string path) {
        vector<string> parts;
        istringstream input(path);
        string s;
        while (getline(input, s, '/')) {
            if (s.empty() || s == ".") continue;
            if (s == "..") {
                if (!parts.empty()) parts.pop_back();
            } else
                parts.push_back(s);
        }
        string out;
        for (auto& p : parts) {
            out += '/';
            out += p;
        }
        return out.empty() ? "/" : out;
    }
};
