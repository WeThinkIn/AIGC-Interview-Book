class Solution {
public:
    int lengthLongestPath(string input) {
        int n = input.size(), best = 0;
        vector<int> prefix(n + 2);
        for (int i = 0; i < n;) {
            int depth = 0;
            while (i < n && input[i] == '\t') {
                depth++;
                i++;
            }
            int start = i;
            bool file = false;
            while (i < n && input[i] != '\n') {
                if (input[i] == '.') file = true;
                i++;
            }
            int len = prefix[depth] + i - start;
            if (file)
                best = max(best, len);
            else
                prefix[depth + 1] = len + 1;
            i++;
        }
        return best;
    }
};
