class Solution {
public:
    int getMaxRepetitions(string s1, int n1, string s2, int n2) {
        int m = s2.size(), i = 0, done = 0, pos = 0;
        vector<int> first(m, -1), blocks(m);
        while (i < n1) {
            if (first[pos] != -1) {
                int period = i - first[pos], gain = done - blocks[pos], cycles = (n1 - i) / period;
                i += period * cycles;
                done += gain * cycles;
                if (i == n1) break;
            } else {
                first[pos] = i;
                blocks[pos] = done;
            }
            for (char c : s1)
                if (c == s2[pos] && ++pos == m) {
                    done++;
                    pos = 0;
                }
            i++;
        }
        return done / n2;
    }
};
