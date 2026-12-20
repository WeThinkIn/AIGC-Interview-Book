class Solution {
public:
    bool isSymmetric(TreeNode* root) {
        if (!root) return true;
        queue<pair<TreeNode*, TreeNode*>> q;
        q.emplace(root->left, root->right);
        while (!q.empty()) {
            auto [a, b] = q.front();
            q.pop();
            if (a == b) continue;
            if (!a || !b || a->val != b->val) return false;
            q.emplace(a->left, b->right);
            q.emplace(a->right, b->left);
        }
        return true;
    }
};
