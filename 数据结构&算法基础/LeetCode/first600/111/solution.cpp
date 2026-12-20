class Solution {
public:
    int minDepth(TreeNode* root) {
        if (!root) return 0;
        queue<TreeNode*> q;
        q.push(root);
        int depth = 0;
        while (!q.empty()) {
            depth++;
            for (int count = q.size(); count > 0; count--) {
                auto p = q.front();
                q.pop();
                if (!p->left && !p->right) return depth;
                if (p->left) q.push(p->left);
                if (p->right) q.push(p->right);
            }
        }
        return depth;
    }
};
