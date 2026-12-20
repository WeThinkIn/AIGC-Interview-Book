class Solution {
public:
    int findRadius(vector<int>& houses, vector<int>& heaters) {
        sort(houses.begin(), houses.end());
        sort(heaters.begin(), heaters.end());
        int j = 0, ans = 0;
        for (int x : houses) {
            while (j + 1 < heaters.size() && abs(x - heaters[j + 1]) <= abs(x - heaters[j]))
                j++;
            ans = max(ans, abs(x - heaters[j]));
        }
        return ans;
    }
};
