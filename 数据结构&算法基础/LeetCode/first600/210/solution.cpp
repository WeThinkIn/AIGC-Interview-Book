class Solution {
public:
    vector<int> findOrder(int numCourses, vector<vector<int>>& prerequisites) {
        vector<vector<int>> after(numCourses);
        vector<int> in(numCourses), order;
        order.reserve(numCourses);
        for (auto& p : prerequisites) {
            after[p[1]].push_back(p[0]);
            ++in[p[0]];
        }
        for (int i = 0; i < numCourses; i++)
            if (!in[i]) order.push_back(i);
        for (int i = 0; i < order.size(); i++)
            for (int v : after[order[i]])
                if (!--in[v]) order.push_back(v);
        if (order.size() != numCourses) order.clear();
        return order;
    }
};
