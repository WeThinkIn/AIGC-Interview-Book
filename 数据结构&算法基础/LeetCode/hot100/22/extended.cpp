class Solution {
    void write(string& path, int pos, int left, int balance, vector<string>& out) {
        if (!left) {
            fill(path.begin() + pos, path.end(), ')');
            out.push_back(path);
            return;
        }
        path[pos] = '(';
        write(path, pos + 1, left - 1, balance + 1, out);
        if (balance) {
            path[pos] = ')';
            write(path, pos + 1, left, balance - 1, out);
        }
    }

public:
    vector<string> generateParenthesis(int n) {
        int count = 1;
        for (int i = 0; i < n; i++)
            count = count * (4 * i + 2) / (i + 2);
        vector<string> out;
        out.reserve(count);
        string path(n * 2, ')');
        write(path, 0, n, 0, out);
        return out;
    }
};
