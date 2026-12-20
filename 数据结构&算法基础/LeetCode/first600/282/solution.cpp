class Solution {
public:
    vector<string> addOperators(string num, int target) {
        vector<string> out;
        string path;
        path.reserve(num.size() * 2);
        auto dfs = [&](auto&& self, int i, long long value, long long last) -> void {
            if (i == num.size()) {
                if (value == target) out.push_back(path);
                return;
            }
            int start = path.size();
            long long x = 0;
            for (int j = i; j < num.size(); j++) {
                if (j != i && num[i] == '0') break;
                x = x * 10 + num[j] - '0';
                if (i) path += '+';
                path.append(num, i, j - i + 1);
                if (!i)
                    self(self, j + 1, x, x);
                else {
                    self(self, j + 1, value + x, x);
                    path[start] = '-';
                    self(self, j + 1, value - x, -x);
                    path[start] = '*';
                    self(self, j + 1, value - last + last * x, last * x);
                }
                path.resize(start);
            }
        };
        dfs(dfs, 0, 0, 0);
        return out;
    }
};
