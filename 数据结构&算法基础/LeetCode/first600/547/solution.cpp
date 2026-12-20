class Solution {
public:
    int findCircleNum(vector<vector<int>>& isConnected) {
        int n = isConnected.size(), count = 0;
        vector<int> q(n);
        vector<char> seen(n);
        for (int i = 0; i < n; i++) {
            if (seen[i] != 0) continue;
            seen[i] = 1;
            count++;
            int head = 0, tail = 0;
            q[tail++] = i;
            while (head < tail) {
                int p = q[head++];
                for (int j = 0; j < n; j++)
                    if (seen[j] == 0 && isConnected[p][j] == 1) {
                        seen[j] = 1;
                        q[tail++] = j;
                    }
            }
        }
        return count;
    }
};
