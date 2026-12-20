class Solution {
public:
    int maxDepth(TreeNode* root) {
        if (!root) return 0;
        queue<TreeNode*> q;
        q.push(root);
        int depth = 0;
        while (!q.empty()) {
            ++depth;
            for (int rest = q.size(); rest; --rest) {
                auto u = q.front();
                q.pop();
                if (u->left) q.push(u->left);
                if (u->right) q.push(u->right);
            }
        }
        return depth;
    }
};
