class Solution {
public:
    vector<string> findRestaurant(vector<string>& list1, vector<string>& list2) {
        unordered_map<string_view, int> pos;
        for (int i = 0; i < list1.size(); i++)
            pos.emplace(list1[i], i);
        int best = INT_MAX;
        vector<string> out;
        for (int i = 0; i < list2.size() && i <= best; i++) {
            auto p = pos.find(list2[i]);
            if (p == pos.end()) continue;
            int sum = i + p->second;
            if (sum < best) {
                best = sum;
                out.clear();
            }
            if (sum == best) out.push_back(list2[i]);
        }
        return out;
    }
};
