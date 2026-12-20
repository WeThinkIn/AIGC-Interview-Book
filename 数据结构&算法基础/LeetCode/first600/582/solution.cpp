class Solution {
public:
    vector<int> killProcess(vector<int>& pid, vector<int>& ppid, int kill) {
        unordered_map<int, vector<int>> children;
        for (int i = 0; i < pid.size(); i++)
            children[ppid[i]].push_back(pid[i]);
        vector<int> ans{kill};
        for (int i = 0; i < ans.size(); i++) {
            auto p = children.find(ans[i]);
            if (p != children.end()) ans.insert(ans.end(), p->second.begin(), p->second.end());
        }
        return ans;
    }
};
