class Solution {
public:
    int findMinMoves(vector<int>& machines) {
        int sum = 0, n = machines.size();
        for (int x : machines)
            sum += x;
        if (sum % n != 0) return -1;
        int flow = 0, best = 0;
        for (int x : machines) {
            int extra = x - sum / n;
            flow += extra;
            best = max(best, max(extra, abs(flow)));
        }
        return best;
    }
};
