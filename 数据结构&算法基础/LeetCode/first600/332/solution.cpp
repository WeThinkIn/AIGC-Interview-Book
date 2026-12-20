class Solution {
public:
    vector<string> findItinerary(vector<vector<string>>& tickets) {
        unordered_map<string, vector<string>> edges;
        for (auto& t : tickets)
            edges[t[0]].push_back(t[1]);
        for (auto& [_, v] : edges)
            sort(v.rbegin(), v.rend());
        vector<string> stack{"JFK"}, ans;
        while (!stack.empty()) {
            auto& next = edges[stack.back()];
            if (next.empty()) {
                ans.push_back(stack.back());
                stack.pop_back();
            } else {
                stack.push_back(next.back());
                next.pop_back();
            }
        }
        reverse(ans.begin(), ans.end());
        return ans;
    }
};
