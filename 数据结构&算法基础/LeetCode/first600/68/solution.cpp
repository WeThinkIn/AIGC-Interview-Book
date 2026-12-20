class Solution {
public:
    vector<string> fullJustify(vector<string>& words, int maxWidth) {
        vector<string> out;
        for (int i = 0; i < words.size();) {
            int end = i, sum = 0;
            while (end < words.size() && sum + (end - i) + words[end].size() <= maxWidth)
                sum += words[end++].size();
            int gaps = end - i - 1, spaces = maxWidth - sum;
            bool last = end == words.size();
            string line = words[i];
            for (int j = 0; j < gaps; j++) {
                int cnt = last ? 1 : spaces / gaps + (j < spaces % gaps);
                line.append(cnt, ' ');
                line += words[i + 1 + j];
            }
            line.append(maxWidth - line.size(), ' ');
            out.push_back(move(line));
            i = end;
        }
        return out;
    }
};
