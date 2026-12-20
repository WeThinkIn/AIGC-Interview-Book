class Solution {
    char cache[4];
    int start = 0, end = 0;

public:
    int read(char* buf, int n) {
        int copied = 0;
        while (copied < n) {
            if (start == end) {
                end = read4(cache);
                start = 0;
                if (!end) break;
            }
            int take = min(end - start, n - copied);
            copy_n(cache + start, take, buf + copied);
            copied += take;
            start += take;
        }
        return copied;
    }
};
