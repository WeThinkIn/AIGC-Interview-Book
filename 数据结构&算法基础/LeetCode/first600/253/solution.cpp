class Solution {
public:
    int minMeetingRooms(vector<vector<int>>& intervals) {
        vector<int> starts, ends;
        for (auto& v : intervals) {
            starts.push_back(v[0]);
            ends.push_back(v[1]);
        }
        sort(starts.begin(), starts.end());
        sort(ends.begin(), ends.end());
        int used = 0, free = 0;
        for (int x : starts)
            if (x >= ends[free])
                free++;
            else
                used++;
        return used;
    }
};
