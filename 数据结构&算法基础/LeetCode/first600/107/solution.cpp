class Solution {
public:
    vector<vector<int>> levelOrderBottom(TreeNode* root) {
        vector<vector<int>> out;
        if (!root) return out;
        queue<TreeNode*> q;
        q.push(root);
        while (!q.empty()) {
            auto& row = out.emplace_back();
            int size = q.size();
            row.reserve(size);
            while (size--) {
                auto p = q.front();
                q.pop();
                row.push_back(p->val);
                if (p->left) q.push(p->left);
                if (p->right) q.push(p->right);
            }
        }
        reverse(out.begin(), out.end());
        return out;
    }
};
