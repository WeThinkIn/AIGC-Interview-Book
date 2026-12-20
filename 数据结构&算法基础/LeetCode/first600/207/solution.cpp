class Solution {
public:
    bool canFinish(int numCourses, vector<vector<int>>& prerequisites) {
        vector<vector<int>> edges(numCourses);
        vector<int> degree(numCourses);
        for (auto& e : prerequisites) {
            edges[e[1]].push_back(e[0]);
            degree[e[0]]++;
        }
        vector<int> order;
        order.reserve(numCourses);
        for (int i = 0; i < numCourses; i++)
            if (!degree[i]) order.push_back(i);
        for (int i = 0; i < order.size(); i++)
            for (int v : edges[order[i]])
                if (--degree[v] == 0) order.push_back(v);
        return order.size() == numCourses;
    }
};
