class Solution {
public:
    bool canFinish(int numCourses, vector<vector<int>>& prerequisites) {
        vector<int> offsets(numCourses + 1), indegree(numCourses), edges(prerequisites.size());
        for (const auto& r : prerequisites) {
            ++offsets[r[1] + 1];
            ++indegree[r[0]];
        }
        partial_sum(offsets.begin(), offsets.end(), offsets.begin());
        auto next = offsets;
        for (const auto& r : prerequisites)
            edges[next[r[1]]++] = r[0];
        vector<int> q(numCourses);
        int a = 0, b = 0;
        for (int i = 0; i < numCourses; i++)
            if (!indegree[i]) q[b++] = i;
        while (a < b) {
            int u = q[a++];
            for (int j = offsets[u]; j < offsets[u + 1]; j++) {
                int v = edges[j];
                if (--indegree[v] == 0) q[b++] = v;
            }
        }
        return b == numCourses;
    }
};
