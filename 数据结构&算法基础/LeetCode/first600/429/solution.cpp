class Solution {
public:
    vector<vector<int>> levelOrder(Node* root) {
        vector<vector<int>> ans;
        if (!root) return ans;
        queue<Node*> q;
        q.push(root);
        while (!q.empty()) {
            int size = q.size();
            auto& row = ans.emplace_back();
            row.reserve(size);
            while (size--) {
                auto p = q.front();
                q.pop();
                row.push_back(p->val);
                for (auto c : p->children)
                    q.push(c);
            }
        }
        return ans;
    }
};
