class Solution {
public:
    int coinChange(vector<int>& coins, int amount) {
        if (amount == 0) return 0;
        vector<char> seen(amount + 1);
        vector<int> queue{0};
        queue.reserve(amount + 1);
        int begin = 0, depth = 0;
        while (begin < queue.size()) {
            int end = queue.size();
            ++depth;
            while (begin < end) {
                int v = queue[begin++];
                for (int c : coins) {
                    if (c > amount - v) continue;
                    if (c == amount - v) return depth;
                    if (!seen[v + c]) {
                        seen[v + c] = 1;
                        queue.push_back(v + c);
                    }
                }
            }
        }
        return -1;
    }
};
