class Solution {
public:
    bool sequenceReconstruction(vector<int>& nums, vector<vector<int>>& sequences) {
        int n = nums.size();
        vector<int> pos(n + 1);
        for (int i = 0; i < n; i++)
            pos[nums[i]] = i;
        vector<char> seen(n), forced(n);
        for (auto& seq : sequences) {
            int last = -2;
            for (int x : seq) {
                if (x < 1 || x > n || pos[x] <= last) return false;
                int p = pos[x];
                seen[p] = true;
                if (p == last + 1) forced[p] = true;
                last = p;
            }
        }
        for (int i = 0; i < n; i++)
            if (!seen[i] || (i > 0 && !forced[i])) return false;
        return true;
    }
};
