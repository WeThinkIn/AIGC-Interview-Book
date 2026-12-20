class Solution {
public:
    int compress(vector<char>& chars) {
        int write = 0;
        for (int i = 0; i < chars.size();) {
            int j = i + 1;
            while (j < chars.size() && chars[j] == chars[i])
                ++j;
            chars[write++] = chars[i];
            int count = j - i;
            if (count > 1) {
                int start = write;
                while (count > 0) {
                    chars[write++] = (char)('0' + count % 10);
                    count /= 10;
                }
                for (int l = start, r = write - 1; l < r; l++, r--) {
                    char t = chars[l];
                    chars[l] = chars[r];
                    chars[r] = t;
                }
            }
            i = j;
        }
        return write;
    }
};
