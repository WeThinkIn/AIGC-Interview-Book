class Solution {
public:
    int findMaximizedCapital(int k, int w, vector<int>& profits, vector<int>& capital) {
        vector<pair<int, int>> projects;
        for (int i = 0; i < profits.size(); i++)
            projects.emplace_back(capital[i], profits[i]);
        sort(projects.begin(), projects.end());
        priority_queue<int> q;
        int i = 0;
        while (k-- > 0) {
            while (i < projects.size() && projects[i].first <= w)
                q.push(projects[i++].second);
            if (q.empty() || !q.top()) break;
            w += q.top();
            q.pop();
        }
        return w;
    }
};
