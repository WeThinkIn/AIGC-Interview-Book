class Solution {
public:
    vector<vector<int>> zigzagLevelOrder(TreeNode* root) {
        vector<vector<int>> out;
        if (!root) return out;
        queue<TreeNode*> q;
        q.push(root);
        bool rev = false;
        while (!q.empty()) {
            int size = q.size();
            auto& row = out.emplace_back(size);
            for (int i = 0; i < size; i++) {
                auto p = q.front();
                q.pop();
                row[rev ? size - 1 - i : i] = p->val;
                if (p->left) q.push(p->left);
                if (p->right) q.push(p->right);
            }
            rev = !rev;
        }
        return out;
    }
};
