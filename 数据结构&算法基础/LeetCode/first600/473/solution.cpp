class Solution {
    bool fillSides(const vector<int>& a, int i, int side[], int target) {
        if (i < 0) return true;
        int x = a[i];
        for (int k = 0; k < 4; k++) {
            bool used = false;
            for (int j = 0; j < k; j++)
                if (side[k] == side[j]) used = true;
            if (used || side[k] + x > target) continue;
            side[k] += x;
            if (fillSides(a, i - 1, side, target)) return true;
            side[k] -= x;
            if (side[k] == 0) break;
        }
        return false;
    }

public:
    bool makesquare(vector<int>& matchsticks) {
        int sum = accumulate(matchsticks.begin(), matchsticks.end(), 0);
        if (sum % 4) return false;
        sort(matchsticks.begin(), matchsticks.end());
        int side[4] = {};
        return fillSides(matchsticks, (int)matchsticks.size() - 1, side, sum / 4);
    }
};
